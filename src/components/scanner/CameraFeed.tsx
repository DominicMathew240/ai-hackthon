import React, { useState, useEffect } from 'react';
import { Camera } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { cn, getDiagnosisTone } from '../../lib/utils';

export function CameraFeed({ 
  isScanning, 
  diagnosis, 
  videoRef, 
  isExpertMode = false 
}: { 
  isScanning: boolean; 
  diagnosis: string; 
  videoRef: React.RefObject<HTMLVideoElement | null>; 
  isExpertMode?: boolean;
}) {
  const [error, setError] = useState<string | null>(null);
  const diagnosisTone = getDiagnosisTone(diagnosis);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let isMounted = true;
    
    async function setupCamera() {
      try {
        const mediaStream = await navigator.mediaDevices.getUserMedia({ 
          video: { facingMode: 'environment' } 
        });
        
        if (!isMounted) {
          mediaStream.getTracks().forEach(track => track.stop());
          return;
        }
        
        stream = mediaStream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch (err) {
        console.error("Error accessing camera:", err);
        if (isMounted) {
          setError("Camera access denied or unavailable.");
        }
      }
    }

    setupCamera();

    return () => {
      isMounted = false;
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [videoRef]);

  return (
    <div className="relative w-full aspect-4/3 bg-black rounded-xl overflow-hidden border border-zinc-800 shadow-2xl">
      {error ? (
        <div className="absolute inset-0 flex items-center justify-center text-zinc-500 font-mono text-sm p-4 text-center">
          {error}
        </div>
      ) : (
        <video 
          ref={videoRef} 
          autoPlay 
          playsInline 
          muted 
          className="absolute inset-0 w-full h-full object-cover opacity-80"
        />
      )}

      {/* Scanning Overlay */}
      <AnimatePresence>
        {isScanning && (
          <motion.div 
            initial={{ top: '0%' }}
            animate={{ top: '100%' }}
            transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
            className="absolute left-0 right-0 h-1 bg-emerald-500/50 shadow-[0_0_15px_rgba(16,185,129,0.8)] z-10"
          />
        )}
      </AnimatePresence>

      {/* Expert Mode CV Overlay */}
      {isExpertMode && !isScanning && diagnosis !== 'Waiting for Scan...' && (
        <div className={cn(
          "absolute inset-0 pointer-events-none mix-blend-screen opacity-50 z-5",
          diagnosisTone === 'alert'
            ? "bg-[radial-gradient(circle_at_center,rgba(244,63,94,0.3)_0%,transparent_70%)]"
            : diagnosisTone === 'warning'
              ? "bg-[radial-gradient(circle_at_center,rgba(249,115,22,0.3)_0%,transparent_70%)]"
              : "bg-[radial-gradient(circle_at_center,rgba(16,185,129,0.3)_0%,transparent_70%)]"
        )}>
           <div className="absolute inset-x-0 inset-y-1/3 border-y border-dashed border-zinc-400/20" />
           <div className="absolute inset-y-0 inset-x-1/3 border-x border-dashed border-zinc-400/20" />
           <div className="absolute inset-y-0 inset-x-2/3 border-x border-dashed border-zinc-400/20" />
           
           {diagnosisTone === 'alert' && (
             <>
               <motion.div 
                 initial={{ opacity: 0, scale: 0.8 }}
                 animate={{ opacity: [0, 1, 0.5], scale: 1 }}
                 transition={{ duration: 1 }}
                 className="absolute top-1/4 left-1/3 w-32 h-32 border border-red-500/80 bg-red-500/10"
               >
                 <div className="absolute -top-6 left-0 text-[10px] font-mono text-red-400 bg-red-500/10 px-1 border border-red-500/20">CONF: 89%</div>
               </motion.div>
               <motion.div 
                 initial={{ opacity: 0, scale: 0.8 }}
                 animate={{ opacity: [0, 1, 0.5], scale: 1 }}
                 transition={{ duration: 1, delay: 0.3 }}
                 className="absolute bottom-1/3 right-1/4 w-24 h-24 border border-red-500/80 bg-red-500/10"
               >
                  <div className="absolute -top-6 left-0 text-[10px] font-mono text-red-400 bg-red-500/10 px-1 border border-red-500/20">LESION DETECTED</div>
               </motion.div>
             </>
           )}
        </div>
      )}

      {/* Corner Brackets */}
      <div className="absolute top-4 left-4 w-8 h-8 border-t-2 border-l-2 border-emerald-500/50 rounded-tl-lg z-10" />
      <div className="absolute top-4 right-4 w-8 h-8 border-t-2 border-r-2 border-emerald-500/50 rounded-tr-lg z-10" />
      <div className="absolute bottom-4 left-4 w-8 h-8 border-b-2 border-l-2 border-emerald-500/50 rounded-bl-lg z-10" />
      <div className="absolute bottom-4 right-4 w-8 h-8 border-b-2 border-r-2 border-emerald-500/50 rounded-br-lg z-10" />

      {/* Visual Feed Status */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-black/80 backdrop-blur-md px-4 py-3 rounded-2xl border border-zinc-800 flex flex-col items-center gap-1 w-11/12 max-w-sm text-center z-10">
        <div className="flex items-center gap-2 mb-1">
          <Camera className="w-4 h-4 text-emerald-400" />
          <span className="font-mono text-[10px] text-zinc-400 uppercase tracking-wider">
             {isExpertMode ? 'CV PIPELINE OUTPUT' : 'VISUAL FEED'}
          </span>
        </div>
        <span className={cn(
          "font-mono text-sm uppercase tracking-wider font-bold",
          diagnosisTone === 'alert' ? "text-rose-400" : diagnosisTone === 'warning' ? "text-orange-400" : "text-emerald-400"
        )}>
          {isScanning ? 'Analyzing...' : diagnosis === 'Waiting for Scan...' ? 'Ready' : diagnosis}
        </span>
      </div>
    </div>
  );
}
