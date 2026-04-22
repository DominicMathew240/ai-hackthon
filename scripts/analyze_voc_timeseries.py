#!/usr/bin/env python3
"""
VOC Time-Series Analysis Script for SenseByTUAI

Usage:
    python analyze_voc_timeseries.py voc_sensor_data.csv
    python analyze_voc_timeseries.py voc_sensor_data.csv --output-dir ./analysis

Requirements:
    pip install pandas matplotlib seaborn numpy
"""

import argparse
import sys
from pathlib import Path

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install required packages: pip install pandas matplotlib seaborn numpy")
    sys.exit(1)


def load_data(filepath):
    """Load and preprocess VOC sensor data."""
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    return df


def basic_stats(df):
    """Print basic statistics."""
    print("=" * 60)
    print("BASIC STATISTICS")
    print("=" * 60)
    print(f"\nTotal records: {len(df)}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"Duration: {df.index.max() - df.index.min()}")
    print("\nSensor value statistics:")
    print(df[['mq2', 'mq3', 'mq135']].describe().round(2))


def voc_signature_analysis(df):
    """Analyze VOC signature distribution."""
    if 'voc_signature' not in df.columns:
        print("\n[!] VOC signature column not found. Skipping signature analysis.")
        return
    
    print("\n" + "=" * 60)
    print("VOC SIGNATURE ANALYSIS")
    print("=" * 60)
    
    sig_counts = df['voc_signature'].value_counts()
    print("\nSignature distribution:")
    for sig, count in sig_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {sig:20s}: {count:5d} ({pct:5.1f}%)")


def plot_timeseries(df, output_dir):
    """Plot sensor time series."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    # Raw sensor values
    df['mq2'].plot(ax=axes[0], color='#3b82f6', linewidth=0.8, label='MQ-2')
    axes[0].set_ylabel('MQ-2 (Combustible)')
    axes[0].set_title('VOC Sensor Time Series', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    df['mq3'].plot(ax=axes[1], color='#10b981', linewidth=0.8, label='MQ-3')
    axes[1].set_ylabel('MQ-3 (Alcohol)')
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    df['mq135'].plot(ax=axes[2], color='#f59e0b', linewidth=0.8, label='MQ-135')
    axes[2].set_ylabel('MQ-135 (VOCs)')
    axes[2].legend(loc='upper left')
    axes[2].grid(True, alpha=0.3)
    
    # Environmental
    if 'temperature' in df.columns and df['temperature'].notna().any():
        df['temperature'].plot(ax=axes[3], color='#ef4444', linewidth=1, label='Temperature')
        axes[3].set_ylabel('Temperature (°C)')
        axes[3].legend(loc='upper left')
        axes[3].grid(True, alpha=0.3)
    
    axes[3].set_xlabel('Time')
    plt.tight_layout()
    
    output_path = output_dir / 'voc_timeseries.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[✓] Saved: {output_path}")
    plt.close()


def plot_voc_ratios(df, output_dir):
    """Plot VOC signature ratios."""
    if 'mq3_mq2_ratio' not in df.columns:
        print("\n[!] Ratio columns not found. Skipping ratio plots.")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # MQ-3/MQ-2 Ratio (Ethanol signature)
    df['mq3_mq2_ratio'].plot(ax=axes[0], color='#f97316', linewidth=0.8)
    axes[0].axhline(y=2.0, color='red', linestyle='--', linewidth=1.5, 
                    label='Fermentation threshold (>2.0)')
    axes[0].axhline(y=1.0, color='green', linestyle='--', linewidth=1, alpha=0.5,
                    label='Healthy baseline (<1.0)')
    axes[0].set_ylabel('MQ-3 / MQ-2 Ratio')
    axes[0].set_title('VOC Signature Ratios', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    # MQ-135/MQ-2 Ratio (VOC signature)
    df['mq135_mq2_ratio'].plot(ax=axes[1], color='#a855f7', linewidth=0.8)
    axes[1].axhline(y=3.0, color='red', linestyle='--', linewidth=1.5,
                    label='Bacterial stress threshold (>3.0)')
    axes[1].axhline(y=2.0, color='orange', linestyle='--', linewidth=1, alpha=0.5,
                    label='Elevated threshold (>2.0)')
    axes[1].set_ylabel('MQ-135 / MQ-2 Ratio')
    axes[1].set_xlabel('Time')
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'voc_ratios.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[✓] Saved: {output_path}")
    plt.close()


def plot_signature_distribution(df, output_dir):
    """Plot VOC signature distribution."""
    if 'voc_signature' not in df.columns:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart
    sig_counts = df['voc_signature'].value_counts()
    colors = {'healthy': '#10b981', 'balanced': '#3b82f6', 
              'fermentation': '#f59e0b', 'bacterial_voc': '#8b5cf6',
              'severe_stress': '#ef4444'}
    pie_colors = [colors.get(s, '#6b7280') for s in sig_counts.index]
    
    axes[0].pie(sig_counts.values, labels=sig_counts.index, autopct='%1.1f%%',
                colors=pie_colors, startangle=90)
    axes[0].set_title('VOC Signature Distribution', fontsize=12, fontweight='bold')
    
    # Bar chart with counts
    sig_counts.plot(kind='bar', ax=axes[1], color=pie_colors)
    axes[1].set_title('VOC Signature Counts', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Signature')
    axes[1].set_ylabel('Count')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = output_dir / 'voc_signatures.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[✓] Saved: {output_path}")
    plt.close()


def plot_correlation_heatmap(df, output_dir):
    """Plot correlation heatmap."""
    numeric_cols = ['mq2', 'mq3', 'mq135', 'temperature', 'humidity', 'pressure',
                    'mq3_mq2_ratio', 'mq135_mq2_ratio']
    available_cols = [c for c in numeric_cols if c in df.columns and df[c].notna().any()]
    
    if len(available_cols) < 2:
        print("\n[!] Not enough numeric columns for correlation analysis.")
        return
    
    corr = df[available_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, 
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('Sensor Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = output_dir / 'voc_correlation.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[✓] Saved: {output_path}")
    plt.close()


def plot_hourly_pattern(df, output_dir):
    """Plot hourly averages."""
    df['hour'] = df.index.hour
    
    hourly = df.groupby('hour')[['mq2', 'mq3', 'mq135']].mean()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    hourly.plot(ax=ax, marker='o', linewidth=2)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Average Sensor Value')
    ax.set_title('Average VOC Levels by Hour of Day', fontsize=14, fontweight='bold')
    ax.legend(title='Sensor')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 24, 2))
    
    plt.tight_layout()
    output_path = output_dir / 'voc_hourly_pattern.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[✓] Saved: {output_path}")
    plt.close()


def detect_anomalies(df, output_dir):
    """Simple Z-score anomaly detection."""
    def zscore_anomalies(series, threshold=3):
        z_scores = np.abs((series - series.mean()) / series.std())
        return z_scores > threshold
    
    # Detect anomalies in each sensor
    for sensor in ['mq2', 'mq3', 'mq135']:
        col_name = f'{sensor}_anomaly'
        df[col_name] = zscore_anomalies(df[sensor])
    
    # Summary
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION (Z-Score > 3)")
    print("=" * 60)
    for sensor in ['mq2', 'mq3', 'mq135']:
        count = df[f'{sensor}_anomaly'].sum()
        print(f"  {sensor.upper()} anomalies: {count}")
    
    # Plot MQ-3 anomalies (most relevant for fermentation)
    fig, ax = plt.subplots(figsize=(14, 6))
    df['mq3'].plot(ax=ax, color='#10b981', alpha=0.6, label='MQ-3')
    
    anomalies = df[df['mq3_anomaly']]
    if len(anomalies) > 0:
        ax.scatter(anomalies.index, anomalies['mq3'], 
                  color='red', s=50, zorder=5, label=f'Anomalies ({len(anomalies)})')
    
    ax.set_ylabel('MQ-3 Value')
    ax.set_xlabel('Time')
    ax.set_title('MQ-3 Ethanol Sensor with Anomalies', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'voc_anomalies.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[✓] Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Analyze VOC time-series data from SenseByTUAI'
    )
    parser.add_argument('csv_file', help='Path to CSV file from /api/sensors/export')
    parser.add_argument('--output-dir', '-o', default='./voc_analysis',
                       help='Output directory for plots (default: ./voc_analysis)')
    parser.add_argument('--skip-anomalies', action='store_true',
                       help='Skip anomaly detection')
    
    args = parser.parse_args()
    
    # Check input file
    csv_path = Path(args.csv_file)
    if not csv_path.exists():
        print(f"Error: File not found: {csv_path}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from: {csv_path}")
    df = load_data(csv_path)
    
    # Analysis
    basic_stats(df)
    voc_signature_analysis(df)
    
    # Plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    
    plot_timeseries(df, output_dir)
    plot_voc_ratios(df, output_dir)
    plot_signature_distribution(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_hourly_pattern(df, output_dir)
    
    if not args.skip_anomalies:
        detect_anomalies(df, output_dir)
    
    print("\n" + "=" * 60)
    print(f"Analysis complete! Output saved to: {output_dir.absolute()}")
    print("=" * 60)


if __name__ == '__main__':
    main()
