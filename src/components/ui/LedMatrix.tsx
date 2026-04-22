import React, { useState, useEffect } from 'react';
import { cn } from '../../lib/utils';

export function LedMatrix({ status }: { status: 'connecting' | 'ready' | 'scanning' | 'alert' }) {
  const [frame, setFrame] = useState<string[]>(Array(8).fill("000000000000"));
  const [opacity, setOpacity] = useState(1);

  useEffect(() => {
    let interval: NodeJS.Timeout;
    
    if (status === 'connecting' || status === 'scanning') {
      let col = 0;
      interval = setInterval(() => {
        const newFrame = Array(8).fill("000000000000");
        for (let r = 0; r < 8; r++) {
          let rowStr = "";
          for (let c = 0; c < 12; c++) {
            // Loading bar fills up from left to right
            rowStr += (c <= col) ? "1" : "0";
          }
          newFrame[r] = rowStr;
        }
        setFrame(newFrame);
        col = (col + 1) % 12;
        setOpacity(1);
      }, 150);
    } else if (status === 'ready') {
      setFrame([
        "000000000001",
        "000000000011",
        "000000000110",
        "000000001100",
        "100000011000",
        "110000110000",
        "011001100000",
        "001111000000"
      ]);
      setOpacity(1);
    } else if (status === 'alert') {
      setFrame([
        "110000000011",
        "011000000110",
        "001100001100",
        "000110011000",
        "000011110000",
        "000110011000",
        "001100001100",
        "110000000011"
      ]);
      // Pulsing effect
      let isVisible = true;
      interval = setInterval(() => {
        isVisible = !isVisible;
        setOpacity(isVisible ? 1 : 0.2);
      }, 300);
    }
    
    return () => clearInterval(interval);
  }, [status]);

  return (
    <div className="bg-[#1a0505] p-2 rounded-xl border border-red-900/30 inline-block shadow-inner">
      <div className="grid grid-rows-8 gap-[3px]" style={{ opacity, transition: 'opacity 0.1s' }}>
        {frame.map((row, rIdx) => (
          <div key={rIdx} className="flex gap-[3px]">
            {row.split('').map((cell, cIdx) => (
              <div 
                key={cIdx} 
                className={cn(
                  "w-1.5 h-1.5 sm:w-2 sm:h-2 rounded-sm transition-colors duration-75",
                  cell === "1" ? "bg-red-500 shadow-[0_0_6px_rgba(239,68,68,0.9)]" : "bg-red-950/40"
                )}
              />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
