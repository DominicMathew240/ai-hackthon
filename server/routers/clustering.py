"""VOC Clustering endpoints for scan pattern analysis.

Provides:
- POST `/api/clustering/analyze` - Run K-Means clustering on scan MQ values
"""
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
import numpy as np

from server.db.database import get_db
from server.db.models import Scan
from server.dataset_scope import DEFAULT_DATASET_SCOPE, apply_scan_dataset_scope, build_dataset_summary

logger = logging.getLogger(__name__)

router = APIRouter()


class ClusteringRequest(BaseModel):
    n_clusters: int = 3
    include_labels: Optional[List[str]] = None  # Filter by specific labels
    include_diagnoses: Optional[List[str]] = None  # Filter by diagnoses
    dataset_scope: Optional[str] = DEFAULT_DATASET_SCOPE


class ClusterInsight(BaseModel):
    cluster_id: int
    size: int
    percentage: float
    avg_mq2: float
    avg_mq3: float
    avg_mq135: float
    dominant_diagnosis: Optional[str]
    diagnosis_breakdown: Dict[str, int]
    interpretation: str
    recommendations: List[str]


class ScanCoordinate(BaseModel):
    scan_id: int
    x: float  # Principal component or ratio-based coordinate
    y: float
    mq2: float
    mq3: float
    mq135: float
    cluster_id: int
    diagnosis: Optional[str]


class ClusteringResponse(BaseModel):
    total_scans: int
    n_clusters: int
    clusters: List[ClusterInsight]
    outliers: List[Dict[str, Any]]
    feature_importance: Dict[str, float]
    scan_coordinates: List[ScanCoordinate]  # For visualization
    dataset_scope: str
    dataset_summary: Dict[str, Any]


def _normalize_features(mq2: float, mq3: float, mq135: float) -> np.ndarray:
    """Normalize sensor values for clustering."""
    # Use ratios and normalized values for better clustering
    total = mq2 + mq3 + mq135
    if total == 0:
        total = 1
    return np.array([
        mq2 / total,
        mq3 / total,
        mq135 / total,
        np.log1p(mq2) / 10,  # Log-scaled for wide dynamic range
        np.log1p(mq3) / 10,
        np.log1p(mq135) / 10,
    ])


def _calculate_ratios(mq2: float, mq3: float, mq135: float) -> Dict[str, float]:
    """Calculate meaningful VOC ratios."""
    return {
        "mq3_mq2": mq3 / (mq2 + 1),  # Ethanol vs combustible
        "mq135_mq2": mq135 / (mq2 + 1),  # VOC vs combustible
        "mq135_mq3": mq135 / (mq3 + 1),  # VOC vs ethanol
        "total_voc": mq2 + mq3 + mq135,
    }


def _kmeans_clustering(
    data: np.ndarray, n_clusters: int, max_iters: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Simple K-Means implementation without sklearn dependency."""
    n_samples, n_features = data.shape
    
    # Initialize centroids randomly
    np.random.seed(42)
    indices = np.random.choice(n_samples, n_clusters, replace=False)
    centroids = data[indices].copy()
    
    labels = np.zeros(n_samples, dtype=int)
    
    for _ in range(max_iters):
        # Assign points to nearest centroid
        distances = np.zeros((n_samples, n_clusters))
        for i in range(n_clusters):
            distances[:, i] = np.sum((data - centroids[i]) ** 2, axis=1)
        new_labels = np.argmin(distances, axis=1)
        
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        
        # Update centroids
        for i in range(n_clusters):
            points_in_cluster = data[labels == i]
            if len(points_in_cluster) > 0:
                centroids[i] = np.mean(points_in_cluster, axis=0)
    
    return labels, centroids


def _detect_outliers(
    scans: List[Scan], labels: np.ndarray, data: np.ndarray
) -> List[Dict[str, Any]]:
    """Detect scan outliers based on distance from cluster center."""
    outliers = []
    n_samples = len(scans)
    
    # Calculate cluster centers
    cluster_centers = {}
    for i in range(max(labels) + 1):
        mask = labels == i
        if np.any(mask):
            cluster_centers[i] = np.mean(data[mask], axis=0)
    
    # Find points far from their cluster center
    for idx, (scan, label) in enumerate(zip(scans, labels)):
        if label not in cluster_centers:
            continue
        center = cluster_centers[label]
        distance = np.sqrt(np.sum((data[idx] - center) ** 2))
        
        # Threshold: 2 standard deviations from mean cluster distance
        cluster_distances = [
            np.sqrt(np.sum((data[j] - center) ** 2))
            for j in range(n_samples) if labels[j] == label
        ]
        mean_dist = np.mean(cluster_distances)
        std_dist = np.std(cluster_distances) or 1
        
        if distance > mean_dist + 2 * std_dist:
            outliers.append({
                "scan_id": scan.id,
                "diagnosis": scan.diagnosis,
                "mq2": scan.mq2,
                "mq3": scan.mq3,
                "mq135": scan.mq135,
                "cluster": int(label),
                "distance_from_center": float(distance),
                "reason": "Unusual sensor pattern compared to cluster peers",
            })
    
    return sorted(outliers, key=lambda x: -x["distance_from_center"])[:5]


def _generate_cluster_insight(
    cluster_id: int,
    scans: List[Scan],
    ratios: List[Dict[str, float]],
    total_scans: int
) -> ClusterInsight:
    """Generate human-readable insights for a cluster."""
    size = len(scans)
    percentage = (size / total_scans) * 100 if total_scans > 0 else 0
    
    # Calculate averages
    avg_mq2 = np.mean([s.mq2 for s in scans]) if scans else 0
    avg_mq3 = np.mean([s.mq3 for s in scans]) if scans else 0
    avg_mq135 = np.mean([s.mq135 for s in scans]) if scans else 0
    
    # Diagnosis breakdown
    diagnoses = {}
    for s in scans:
        d = s.diagnosis or "Unknown"
        diagnoses[d] = diagnoses.get(d, 0) + 1
    dominant = max(diagnoses.items(), key=lambda x: x[1])[0] if diagnoses else None
    
    # Calculate average ratios
    avg_ratios = {
        "mq3_mq2": np.mean([r["mq3_mq2"] for r in ratios]),
        "mq135_mq2": np.mean([r["mq135_mq2"] for r in ratios]),
        "mq135_mq3": np.mean([r["mq135_mq3"] for r in ratios]),
    }
    
    # Generate interpretation
    interpretation_parts = []
    
    # Pattern identification
    if avg_ratios["mq3_mq2"] > 2.0:
        interpretation_parts.append("High ethanol signature suggesting fermentation or waterlogging stress.")
    elif avg_ratios["mq3_mq2"] < 0.5:
        interpretation_parts.append("Low ethanol, high combustible gas pattern typical of fungal decay.")
    
    if avg_ratios["mq135_mq2"] > 2.0:
        interpretation_parts.append("Elevated broad-spectrum VOCs indicating bacterial activity or ammonia presence.")
    
    if avg_mq135 > 300:
        interpretation_parts.append("Very high MQ-135 readings suggest possible fertilizer excess or chemical exposure.")
    
    # Total VOC load
    total_voc = avg_mq2 + avg_mq3 + avg_mq135
    if total_voc < 100:
        interpretation_parts.append("Low overall VOC signature - likely healthy baseline or dormant state.")
    elif total_voc > 500:
        interpretation_parts.append("High total VOC load indicating significant metabolic stress.")
    
    interpretation = " ".join(interpretation_parts) if interpretation_parts else "Mixed sensor pattern requiring further context."
    
    # Generate recommendations
    recommendations = []
    if "fermentation" in interpretation.lower() or avg_ratios["mq3_mq2"] > 2.0:
        recommendations.append("Check soil drainage - may be waterlogged")
        recommendations.append("Inspect roots for rot symptoms")
    if "fungal" in interpretation.lower():
        recommendations.append("Consider fungicide application")
        recommendations.append("Improve air circulation around plants")
    if "bacterial" in interpretation.lower():
        recommendations.append("Remove severely infected plant material")
        recommendations.append("Avoid overhead watering")
    if "fertilizer" in interpretation.lower():
        recommendations.append("Reduce nitrogen application rate")
        recommendations.append("Leach soil with excess water to reduce salt buildup")
    if total_voc < 100 and dominant == "Healthy":
        recommendations.append("Continue current care regimen - baseline appears stable")
    
    if not recommendations:
        recommendations.append("Collect more labeled samples to improve detection confidence")
        recommendations.append("Consider environmental factors (temperature, humidity) during sampling")
    
    return ClusterInsight(
        cluster_id=cluster_id,
        size=size,
        percentage=round(percentage, 1),
        avg_mq2=round(avg_mq2, 1),
        avg_mq3=round(avg_mq3, 1),
        avg_mq135=round(avg_mq135, 1),
        dominant_diagnosis=dominant,
        diagnosis_breakdown=diagnoses,
        interpretation=interpretation,
        recommendations=recommendations[:3],  # Top 3 recommendations
    )


@router.post("/api/clustering/analyze", response_model=ClusteringResponse)
async def analyze_clusters(
    request: ClusteringRequest,
    db: Session = Depends(get_db)
):
    """Run clustering analysis on scan data to identify VOC patterns."""
    
    # Build query
    query = db.query(Scan)
    query = apply_scan_dataset_scope(query, request.dataset_scope, default=DEFAULT_DATASET_SCOPE)
    
    if request.include_labels:
        query = query.filter(Scan.label.in_(request.include_labels))
    if request.include_diagnoses:
        query = query.filter(Scan.diagnosis.in_(request.include_diagnoses))
    
    scans = query.all()
    dataset_summary = build_dataset_summary(scans)
    
    if len(scans) < request.n_clusters * 2:
        # Not enough data for meaningful clustering
        return ClusteringResponse(
            total_scans=len(scans),
            n_clusters=0,
            clusters=[],
            outliers=[],
            feature_importance={},
            scan_coordinates=[],
            dataset_scope=request.dataset_scope or DEFAULT_DATASET_SCOPE,
            dataset_summary=dataset_summary,
        )
    
    # Prepare feature matrix
    features = []
    ratios_list = []
    valid_scans = []
    
    for scan in scans:
        if scan.mq2 is not None and scan.mq3 is not None and scan.mq135 is not None:
            feat = _normalize_features(scan.mq2, scan.mq3, scan.mq135)
            features.append(feat)
            ratios_list.append(_calculate_ratios(scan.mq2, scan.mq3, scan.mq135))
            valid_scans.append(scan)
    
    if len(valid_scans) < request.n_clusters:
        return ClusteringResponse(
            total_scans=len(valid_scans),
            n_clusters=0,
            clusters=[],
            outliers=[],
            feature_importance={},
            scan_coordinates=[],
            dataset_scope=request.dataset_scope or DEFAULT_DATASET_SCOPE,
            dataset_summary=dataset_summary,
        )
    
    data = np.array(features)
    
    # Run K-means clustering
    labels, centroids = _kmeans_clustering(data, request.n_clusters)
    
    # Generate cluster insights
    clusters = []
    for i in range(request.n_clusters):
        cluster_mask = labels == i
        cluster_scans = [valid_scans[j] for j in range(len(valid_scans)) if cluster_mask[j]]
        cluster_ratios = [ratios_list[j] for j in range(len(valid_scans)) if cluster_mask[j]]
        
        if cluster_scans:
            insight = _generate_cluster_insight(
                cluster_id=i,
                scans=cluster_scans,
                ratios=cluster_ratios,
                total_scans=len(valid_scans)
            )
            clusters.append(insight)
    
    # Sort clusters by size (descending)
    clusters.sort(key=lambda x: -x.size)
    
    # Detect outliers
    outliers = _detect_outliers(valid_scans, labels, data)
    
    # Calculate feature importance (simple variance-based)
    feature_importance = {
        "mq2_ratio_variance": float(np.var(data[:, 0])),
        "mq3_ratio_variance": float(np.var(data[:, 1])),
        "mq135_ratio_variance": float(np.var(data[:, 2])),
        "mq2_log_variance": float(np.var(data[:, 3])),
        "mq3_log_variance": float(np.var(data[:, 4])),
        "mq135_log_variance": float(np.var(data[:, 5])),
    }
    
    # Generate scan coordinates for visualization (using 2D projection)
    scan_coordinates = []
    for idx, scan in enumerate(valid_scans):
        # Use meaningful 2D projection: x = MQ-3/MQ-2 ratio (fermentation indicator)
        # y = MQ-135/MQ-2 ratio (VOC/combustible indicator)
        x = scan.mq3 / (scan.mq2 + 1)  # Ethanol signature
        y = scan.mq135 / (scan.mq2 + 1)  # VOC signature
        
        scan_coordinates.append(ScanCoordinate(
            scan_id=scan.id,
            x=round(x, 3),
            y=round(y, 3),
            mq2=scan.mq2,
            mq3=scan.mq3,
            mq135=scan.mq135,
            cluster_id=int(labels[idx]),
            diagnosis=scan.diagnosis
        ))
    
    return ClusteringResponse(
        total_scans=len(valid_scans),
        n_clusters=request.n_clusters,
        clusters=clusters,
        outliers=outliers,
        feature_importance=feature_importance,
        scan_coordinates=scan_coordinates,
        dataset_scope=request.dataset_scope or DEFAULT_DATASET_SCOPE,
        dataset_summary=dataset_summary,
    )


@router.get("/api/clustering/preview")
async def preview_clustering_data(
    dataset_scope: Optional[str] = DEFAULT_DATASET_SCOPE,
    db: Session = Depends(get_db),
):
    """Get preview data for clustering (counts by diagnosis, etc)."""
    scoped_query = apply_scan_dataset_scope(db.query(Scan), dataset_scope, default=DEFAULT_DATASET_SCOPE)
    scoped_scans = scoped_query.all()
    total = len(scoped_scans)
    
    # Count by diagnosis
    diagnosis_counts = {}
    for scan in scoped_scans:
        d = scan.diagnosis or "Unknown"
        diagnosis_counts[d] = diagnosis_counts.get(d, 0) + 1
    
    # Count by label
    label_counts = {}
    for scan in scoped_scans:
        if scan.label:
            label_counts[scan.label] = label_counts.get(scan.label, 0) + 1
    
    return {
        "total_scans": total,
        "diagnosis_distribution": diagnosis_counts,
        "label_distribution": label_counts,
        "sufficient_data": total >= 6,
        "recommended_clusters": min(4, max(2, total // 10)),
        "dataset_scope": dataset_scope or DEFAULT_DATASET_SCOPE,
        "dataset_summary": build_dataset_summary(scoped_scans),
    }
