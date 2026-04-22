// @ts-nocheck
import React, { useState, useRef, useEffect } from 'react';
import {
  PaperPlaneTilt, Robot, User, Warning, ArrowClockwise,
  WifiSlash, Leaf, Brain, X, ListChecks, BookOpen, Star,
  Folder, MapPin, Plant, Notebook, Scan as ScanIcon, Thermometer, Drop, Gauge,
  Clock, FloppyDisk, Eye, EyeSlash, Trash, SidebarSimple
} from '@phosphor-icons/react';
import { cn, getEffectiveDiagnosis } from '../lib/utils';
import { ScanPicker } from '../components/csto/ScanPicker';

// ── Markdown-lite renderer ─────────────────────────────────────────────────────
function renderMarkdown(text) {
  if (!text) return null;
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      const inner = part.slice(2, -2);
      if (inner.endsWith(':') || inner.includes('(')) {
        return (
          <strong key={i} className="block font-bold text-zinc-100 mt-4 mb-1 text-sm first:mt-0">
            {inner}
          </strong>
        );
      }
      return <strong key={i} className="font-semibold text-zinc-100">{inner}</strong>;
    }
    const codeBlocks = part.split(/(```[\s\S]*?```)/g);
    if (codeBlocks.length > 1) {
      return codeBlocks.map((block, j) => {
        if (block.startsWith('```') && block.endsWith('```')) {
          const code = block.slice(3, -3).replace(/^\w+\n/, '');
          return (
            <pre key={j} className="bg-zinc-950 text-emerald-300 font-mono text-xs rounded-lg p-3 my-2 overflow-x-auto whitespace-pre-wrap border border-zinc-800">
              {code}
            </pre>
          );
        }
        return <span key={j}>{renderLines(block)}</span>;
      });
    }
    return <span key={i}>{renderLines(part)}</span>;
  });
}

function renderLines(text) {
  return text.split('\n').map((line, j) => {
    const trimmed = line.trimStart();
    if (trimmed.startsWith('- ') || trimmed.startsWith('• ')) {
      return (
        <div key={j} className="flex items-start gap-2 ml-2 my-0.5">
          <span className="text-emerald-400 mt-1 shrink-0">•</span>
          <span>{trimmed.slice(2)}</span>
        </div>
      );
    }
    const numMatch = trimmed.match(/^(\d+)\.\s(.+)/);
    if (numMatch) {
      return (
        <div key={j} className="flex items-start gap-2 ml-2 my-0.5">
          <span className="font-mono text-xs text-emerald-400 shrink-0 mt-0.5">{numMatch[1]}.</span>
          <span>{numMatch[2]}</span>
        </div>
      );
    }
    if (line === '') return <div key={j} className="h-1" />;
    return <span key={j}>{line}<br /></span>;
  });
}

function ThinkingBubble({ content, forceExpanded = false }) {
  const [expanded, setExpanded] = useState(forceExpanded);
  
  // Update expanded state when forceExpanded changes
  useEffect(() => {
    setExpanded(forceExpanded);
  }, [forceExpanded]);
  
  // Create a clean preview excerpt
  const excerpt = content 
    ? content.replace(/[\n\r]+/g, ' ').substring(0, 60) + '...' 
    : 'Analyzing data...';
  
  return (
    <div className="ml-[36px] mt-1 mb-3 w-full max-w-[80%]">
      {!expanded && (
        <button
          onClick={() => setExpanded(true)}
          className="group flex items-center gap-2 text-xs font-medium text-zinc-400 hover:text-indigo-300 transition-all duration-200 bg-zinc-900 border border-zinc-800 hover:border-indigo-900/50 rounded-lg px-3 py-2 w-full text-left shadow-sm"
        >
          <div className="bg-zinc-800 group-hover:bg-indigo-950/50 rounded-full p-1 transition-colors">
            <Brain size={12} weight="duotone" className="text-zinc-500 group-hover:text-indigo-400 transition-colors" />
          </div>
          <span className="truncate flex-1 font-mono text-[11px] text-zinc-500 group-hover:text-zinc-400">{excerpt}</span>
        </button>
      )}
      {expanded && (
        <div className="bg-zinc-950 border border-indigo-900/40 rounded-xl overflow-hidden shadow-inner flex flex-col pt-0 transition-all duration-300">
          <div className="bg-indigo-950/20 border-b border-indigo-900/30 px-3 py-2 flex justify-between items-center">
             <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wider font-bold text-indigo-400">
               <Brain size={12} weight="fill" className="text-indigo-500" /> CSTO Reasoning
             </div>
             <button 
               onClick={() => setExpanded(false)} 
               className="text-zinc-500 hover:text-zinc-300 transition-colors p-1"
             >
               <X size={12} />
             </button>
          </div>
          <div className="p-3 text-[11px] font-mono text-indigo-200/70 h-[400px] overflow-y-auto whitespace-pre-wrap leading-relaxed custom-scrollbar">
            {content}
          </div>
        </div>
      )}
    </div>
  );
}

function MessageBubble({ message, forceShowThinking = false }) {
  const isUser = message.role === 'user';
  const hasThinking = message.thinking && message.thinking.length > 0;
  const scans = message.scans && Array.isArray(message.scans) ? message.scans : [];

  return (
    <div className={`flex flex-col ${isUser ? 'items-end' : 'items-start'} mb-5 w-full`}>
      {/* If it's a model message with thinking, optionally render it ABOVE the response, or keep it below?
          Actually, let's render thinking ABOVE the final response so the flow makes sense: Question -> Thinking -> Answer */}
      {!isUser && hasThinking && (
        <ThinkingBubble content={message.thinking} forceExpanded={forceShowThinking} />
      )}
      <div className={`flex items-start gap-2 w-full max-w-[85%] ${isUser ? 'flex-row-reverse' : ''}`}>
        <div className={cn(
          'shrink-0 w-7 h-7 rounded-full flex items-center justify-center mt-0.5 shadow-sm',
          isUser ? 'bg-zinc-800 border border-zinc-700' : 'bg-emerald-700 border border-emerald-600'
        )}>
          {isUser
            ? <User size={14} className="text-zinc-400" />
            : <Robot size={14} weight="duotone" className="text-white" />
          }
        </div>
        <div className={cn(
          'rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm w-full',
          isUser
            ? 'bg-zinc-800 border border-zinc-700 text-zinc-100 rounded-tr-none'
            : 'bg-emerald-700/80 text-white rounded-tl-none border border-emerald-600/50'
        )}>
          {scans.length > 0 && (
            <div className="flex flex-col gap-2 mb-3">
              {scans.map((s, idx) => (
                <div key={idx} className="bg-zinc-900 border border-zinc-800 rounded-xl p-3 flex flex-col gap-2 shadow-inner">
                  <div className="flex justify-between items-center text-xs font-mono text-zinc-400">
                    <span className="text-blue-400 font-bold">Scan #{s.id}</span>
                    <span className={s.diagnosis?.toLowerCase().includes('healthy') ? 'text-emerald-400' : 'text-rose-400'}>{s.diagnosis_display || s.diagnosis}</span>
                  </div>
                  {s.image_url && (
                    <img src={s.image_url} alt="Scan Image" className="w-full h-32 object-cover rounded-lg border border-zinc-800" />
                  )}
                  <div className="grid grid-cols-3 gap-1 text-[10px] font-mono text-center">
                    <div className="bg-zinc-950 rounded py-1 border border-zinc-800"><span className="text-zinc-500 block">MQ2</span>{s.mq2?.toFixed(1) || 'N/A'}</div>
                    <div className="bg-zinc-950 rounded py-1 border border-zinc-800"><span className="text-zinc-500 block">MQ3</span>{s.mq3?.toFixed(1) || 'N/A'}</div>
                    <div className="bg-zinc-950 rounded py-1 border border-zinc-800"><span className="text-zinc-500 block">MQ135</span>{s.mq135?.toFixed(1) || 'N/A'}</div>
                  </div>
                  {s.label_display && s.label_display !== 'Unknown' && (
                    <div className="text-[11px] bg-zinc-800/80 rounded px-2 py-1.5 flex justify-between items-center border border-zinc-700/50 mt-1">
                      <span className="text-zinc-400 font-medium">Label:</span>
                      <span className="text-blue-300 font-bold">{s.label_display}</span>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
          {isUser ? message.content : renderMarkdown(message.content)}
        </div>
      </div>
    </div>
  );
}

function StreamingBubble({ content, thinking, isThinking }) {
  const hasThinking = thinking && thinking.length > 0;
  return (
    <div className="flex flex-col items-start mb-5 w-full">
      {isThinking ? (
        <div className="ml-[36px] mb-2 w-full max-w-[80%]">
          <div className="bg-zinc-950 border border-indigo-900/40 rounded-xl overflow-hidden shadow-inner flex flex-col">
            <div className="bg-indigo-950/30 border-b border-indigo-900/30 px-3 py-2 flex items-center gap-2">
               <div className="w-1.5 h-1.5 rounded-full bg-indigo-500 animate-ping"></div>
               <span className="text-[10px] uppercase tracking-wider font-bold text-indigo-400">CSTO Reasoning In Progress</span>
            </div>
            <div className="p-3 text-[11px] font-mono text-indigo-200/70 h-[400px] overflow-y-auto whitespace-pre-wrap leading-relaxed custom-scrollbar">
              {thinking}
              <span className="inline-block w-1.5 h-3 bg-indigo-400/60 ml-1 align-middle animate-pulse" />
            </div>
          </div>
        </div>
      ) : (
        <>
          {hasThinking && <ThinkingBubble content={thinking} />}
          <div className="flex items-start gap-2 w-full max-w-[85%] mt-1">
            <div className="shrink-0 w-7 h-7 rounded-full bg-emerald-700 border border-emerald-600 flex items-center justify-center mt-0.5 shadow-sm">
              <Robot size={14} weight="duotone" className="text-white" />
            </div>
            <div className="bg-emerald-700/80 border border-emerald-600/50 text-white rounded-2xl rounded-tl-none px-4 py-3 text-sm leading-relaxed shadow-sm w-full">
              {renderMarkdown(content)}
              <span className="cursor-blink inline-block w-1.5 h-4 bg-white/60 ml-1 align-middle" />
            </div>
          </div>
        </>
      )}
    </div>
  );
}

const SUGGESTED = [
  'What is our first micro-phase to wire the MQ-3 and BME280?',
  'How do I establish a clean-air baseline before scanning plants?',
  'My MQ-2 readings are unusually high. What could cause this?',
  'What VOC signature indicates fungal blight vs. fermentation rot?',
  'How do I improve my ML model accuracy with only 50 labeled scans?',
];

export default function ChatAdvisor({ initialScanId, onClearScanId, backendOnline }: { initialScanId?: number | null; onClearScanId?: () => void; backendOnline?: boolean }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamContent, setStreamContent] = useState('');
  const [streamThinking, setStreamThinking] = useState('');
  const [isThinking, setIsThinking] = useState(false);
  const [geminiOnline, setGeminiOnline] = useState(null);
  const [isRecommended, setIsRecommended] = useState(false);
  const [resolvedModel, setResolvedModel] = useState('');
  const [qwen2Available, setQwen2Available] = useState<boolean | null>(null);
  
  // Bulk scan selection state
  const [selectedScanIds, setSelectedScanIds] = useState<number[]>([]);
  const [isScanPickerOpen, setIsScanPickerOpen] = useState(false);
  
  // Research mode state
  const [isResearchMode, setIsResearchMode] = useState(false);
  
  // Scan details cache for context panel
  const [scanDetails, setScanDetails] = useState<Record<number, any>>({});
  const [isLoadingScans, setIsLoadingScans] = useState(false);
  
  // Chat history state
  const [chatHistory, setChatHistory] = useState<any[]>([]);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [currentConversationId, setCurrentConversationId] = useState<number | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  
  // Thinking visibility toggle
  const [showThinking, setShowThinking] = useState(false);
  
  const bottomRef = useRef(null);
  const inputRef = useRef(null);

  // Log initialScanId changes (debug)
  useEffect(() => {
    console.log('[ChatAdvisor] initialScanId changed:', initialScanId);
  }, [initialScanId]);

  // Add initialScanId to selected scans when passed
  useEffect(() => {
    if (initialScanId && !selectedScanIds.includes(initialScanId)) {
      setSelectedScanIds(prev => [...prev, initialScanId]);
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialScanId]);

  // Fetch scan details when selection changes
  useEffect(() => {
    if (selectedScanIds.length === 0) {
      setScanDetails({});
      return;
    }
    setIsLoadingScans(true);
    // Get unique IDs to prevent duplicate fetches and duplicate renders
    const uniqueIds = [...new Set(selectedScanIds)];
    Promise.all(
      uniqueIds.map(async (id) => {
        try {
          const res = await fetch(`/api/scans/${id}`);
          if (!res.ok) return null;
          return await res.json();
        } catch {
          return null;
        }
      })
    ).then(scans => {
      const details = {};
      scans.forEach((s: any) => {
        if (s?.id) details[s.id] = s;
      });
      setScanDetails(details);
      setIsLoadingScans(false);
    });
  }, [selectedScanIds]);

  useEffect(() => {
    const check = async () => {
      try {
        const r = await fetch('/api/chat/status');
        if (r.ok) {
          const d = await r.json();
          setGeminiOnline(d.online === true);
        }
      } catch {
        setGeminiOnline(false);
      }
    };
    check();
    const iv = setInterval(check, 10000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamContent, streamThinking]);

  // Load chat history on mount
  useEffect(() => {
    loadChatHistory();
  }, []);

  const loadChatHistory = async () => {
    try {
      const res = await fetch('/api/chat/history');
      if (res.ok) {
        const data = await res.json();
        setChatHistory(data);
      }
    } catch (err) {
      console.error('Failed to load chat history:', err);
    }
  };

  const saveChat = async () => {
    if (messages.length === 0) return;
    setIsSaving(true);
    try {
      const res = await fetch('/api/chat/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: null, // Auto-generate from first user message
          messages: messages.map(m => ({
            role: m.role,
            content: m.content,
            thinking: m.thinking,
            scan_ids: selectedScanIds,
            research_mode: isResearchMode
          }))
        })
      });
      if (res.ok) {
        const data = await res.json();
        setCurrentConversationId(data.id);
        loadChatHistory(); // Refresh history list
      }
    } catch (err) {
      console.error('Failed to save chat:', err);
    } finally {
      setIsSaving(false);
    }
  };

  const loadConversation = async (conversationId: number) => {
    try {
      const res = await fetch(`/api/chat/${conversationId}`);
      if (res.ok) {
        const data = await res.json();
        setMessages(data.messages.map((m: any) => ({
          role: m.role,
          content: m.content,
          thinking: m.thinking
        })));
        setCurrentConversationId(conversationId);
        setIsHistoryOpen(false);
      }
    } catch (err) {
      console.error('Failed to load conversation:', err);
    }
  };

  const deleteConversation = async (conversationId: number) => {
    try {
      const res = await fetch(`/api/chat/${conversationId}`, { method: 'DELETE' });
      if (res.ok) {
        setChatHistory(prev => prev.filter(c => c.id !== conversationId));
        if (currentConversationId === conversationId) {
          setCurrentConversationId(null);
        }
      }
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    }
  };

  const startNewChat = () => {
    setMessages([]);
    setCurrentConversationId(null);
    setSelectedScanIds([]);
    setInput('');
  };

  const sendMessage = async (text) => {
    const userMsg = text.trim();
    if (!userMsg || isStreaming) return;
    setInput('');

    const history = messages.map(m => ({ role: m.role, content: m.content }));
    const newMessages = [...messages, { 
      role: 'user', 
      content: userMsg,
      scans: selectedScanIds.length > 0 ? selectedScanIds.map(id => scanDetails[id]).filter(Boolean) : null
    }];
    setMessages(newMessages);
    setIsStreaming(true);
    setStreamContent('');
    setStreamThinking('');
    setIsThinking(false);

    try {
      const requestBody = { 
        message: userMsg, 
        history, 
        scan_id: initialScanId ?? null,
        scan_ids: selectedScanIds.length > 0 ? selectedScanIds : null,
        research_mode: isResearchMode
      };
      console.log('[ChatAdvisor] Sending request:', { ...requestBody, history: `${history.length} items` });
      console.log('[ChatAdvisor] Full request body:', JSON.stringify(requestBody, null, 2));
      const res = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let fullText = '';
      let thinkBuf = '';
      let inThinkPhase = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          try {
            const data = JSON.parse(line.slice(6));
            if (data.error) {
              setMessages(prev => [...prev, { role: 'assistant', content: `Error: ${data.error}`, thinking: '' }]);
              setIsStreaming(false);
              setStreamContent('');
              return;
            }
            if (data.thinking) {
              inThinkPhase = true;
              thinkBuf = data.thinking;
              setIsThinking(true);
              setStreamThinking(thinkBuf);
            }
            if (data.token) {
              if (inThinkPhase) {
                inThinkPhase = false;
                setIsThinking(false);
                fullText = '';
              }
              fullText += data.token;
              setStreamContent(fullText);
            }
            if (data.done) {
              const finalContent = fullText;
              setMessages(prev => [...prev, {
                role: 'assistant',
                content: finalContent || 'No response',
                thinking: thinkBuf,
              }]);
              setIsStreaming(false);
              setStreamContent('');
              setStreamThinking('');
              setIsThinking(false);
            }
          } catch {}
        }
      }
    } catch (err) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `Connection error: ${err.message}. Please check your internet connection and verify GEMINI_API_KEY is set in the backend .env file.`,
        thinking: '',
      }]);
      setIsStreaming(false);
      setStreamContent('');
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    sendMessage(input);
  };

  const statusBadge = () => {
    if (geminiOnline === null) {
      return {
        text: 'Checking...',
        icon: <ArrowClockwise size={12} className="animate-spin" />,
        cls: 'bg-zinc-900 border-zinc-800 text-zinc-400',
      };
    }
    if (!geminiOnline) {
      return {
        text: 'Gemini Offline',
        icon: <WifiSlash size={12} />,
        cls: 'bg-rose-500/10 border-rose-500/30 text-rose-400',
      };
    }
    return {
      text: 'CSTO-Agent Ready',
      icon: <Robot size={12} weight="duotone" />,
      cls: 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400',
    };
  };

  const badge = statusBadge();

  return (
    <div className="flex flex-col h-full max-w-4xl">
      {/* Header */}
      <div className="flex items-start justify-between mb-4 shrink-0">
        <div>
          <h1 className="font-bold text-2xl text-zinc-100 tracking-tight">CSTO Advisor</h1>
          <p className="text-xs font-mono text-zinc-500 mt-1">AI technical co-founder · CSTO-Agent via Gemini 2.5 Flash</p>
        </div>
        <div
          data-testid="csto-model-status-badge"
          className={cn(
            'flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-mono',
            badge.cls
          )}
        >
          {badge.icon}
          {badge.text}
        </div>
      </div>

      {/* Context & Mode Bar */}
      <div className="mb-3 space-y-2">
        {/* Selected scans context panel */}
        {selectedScanIds.length > 0 && (
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-xl p-3">
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <ScanIcon size={14} className="text-blue-400" weight="duotone" />
                <span className="text-xs font-mono text-zinc-400">Analyzing {selectedScanIds.length} scan{selectedScanIds.length > 1 ? 's' : ''}</span>
              </div>
              <button 
                onClick={() => setSelectedScanIds([])}
                className="text-[10px] font-mono text-zinc-500 hover:text-zinc-300 underline"
              >
                Clear all
              </button>
            </div>
            <div className="space-y-2 max-h-48 overflow-y-auto">
              {isLoadingScans ? (
                <div className="text-xs font-mono text-zinc-500">Loading scan details…</div>
              ) : (
                // Use unique IDs only to prevent duplicate key warnings
                [...new Set(selectedScanIds)].map(id => {
                  const s = scanDetails[id];
                  if (!s) return (
                    <div key={id} className="text-xs font-mono text-zinc-500">
                      Scan #{id} (loading…)
                    </div>
                  );
                  const imgSrc = s.image_url ?? (s.image_file ? `/media/${s.image_file}` : null);
                  return (
                    <div key={id} className="bg-zinc-950/40 rounded-lg p-2.5 border border-zinc-800/60">
                      <div className="flex items-start gap-3">
                        {imgSrc && (
                          <img 
                            src={imgSrc} 
                            alt={`Scan ${s.id}`}
                            className="w-16 h-16 rounded-lg object-cover border border-zinc-800 shrink-0"
                          />
                        )}
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2 mb-1">
                            <span className="text-xs font-mono text-blue-400">#{s.id}</span>
                            <span className="text-xs font-mono text-zinc-200 truncate">{getEffectiveDiagnosis(s)}</span>
                          </div>
                          <div className="grid grid-cols-3 gap-2 mb-1.5">
                            <div className="text-center">
                              <div className="text-sm font-mono font-bold text-zinc-200">{Math.round(s.mq2)}</div>
                              <div className="text-[9px] font-mono text-zinc-500">MQ2</div>
                            </div>
                            <div className="text-center">
                              <div className="text-sm font-mono font-bold text-zinc-200">{Math.round(s.mq3)}</div>
                              <div className="text-[9px] font-mono text-zinc-500">MQ3</div>
                            </div>
                            <div className="text-center">
                              <div className="text-sm font-mono font-bold text-zinc-200">{Math.round(s.mq135)}</div>
                              <div className="text-[9px] font-mono text-zinc-500">MQ135</div>
                            </div>
                          </div>
                          {(s.temperature != null || s.humidity != null) && (
                            <div className="flex items-center gap-3 text-[10px] font-mono text-zinc-500">
                              {s.temperature != null && (
                                <span className="inline-flex items-center gap-1">
                                  <Thermometer size={10} />{s.temperature.toFixed(1)}°C
                                </span>
                              )}
                              {s.humidity != null && (
                                <span className="inline-flex items-center gap-1">
                                  <Drop size={10} />{s.humidity.toFixed(0)}%
                                </span>
                              )}
                            </div>
                          )}
                          {(s.project_name || s.location_name || s.crop_label) && (
                            <div className="flex flex-wrap items-center gap-2 mt-1.5">
                              {s.project_name && (
                                <span className="inline-flex items-center gap-1 text-[10px] font-mono text-zinc-400 bg-zinc-900 rounded px-1.5 py-0.5">
                                  <Folder size={10} />{s.project_name}
                                </span>
                              )}
                              {s.location_name && (
                                <span className="inline-flex items-center gap-1 text-[10px] font-mono text-zinc-400 bg-zinc-900 rounded px-1.5 py-0.5">
                                  <MapPin size={10} />{s.location_name}
                                </span>
                              )}
                              {s.crop_label && (
                                <span className="inline-flex items-center gap-1 text-[10px] font-mono text-zinc-400 bg-zinc-900 rounded px-1.5 py-0.5">
                                  <Plant size={10} />{s.crop_label}
                                </span>
                              )}
                            </div>
                          )}
                        </div>
                        <button 
                          onClick={() => setSelectedScanIds(prev => prev.filter(sid => sid !== id))}
                          className="shrink-0 p-1 rounded-md hover:bg-zinc-800 text-zinc-500 hover:text-zinc-300"
                        >
                          <X size={12} />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}

        {/* Action bar */}
        <div className="flex items-center gap-2 flex-wrap">
          {/* Bulk Select Button */}
          <button
            onClick={() => setIsScanPickerOpen(true)}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-mono transition-colors",
              selectedScanIds.length > 0
                ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
            )}
          >
            <ListChecks size={14} />
            {selectedScanIds.length > 0 ? `${selectedScanIds.length} scans` : 'Select scans'}
          </button>

          {/* Research Mode Toggle */}
          <button
            onClick={() => setIsResearchMode(!isResearchMode)}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-mono transition-colors",
              isResearchMode
                ? "bg-purple-500/10 border-purple-500/30 text-purple-300"
                : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
            )}
          >
            {isResearchMode ? <Star size={14} weight="fill" /> : <BookOpen size={14} />}
            Research Mode {isResearchMode ? 'ON' : 'OFF'}
          </button>

          {/* Thinking Toggle */}
          <button
            onClick={() => setShowThinking(!showThinking)}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-mono transition-colors",
              showThinking
                ? "bg-blue-500/10 border-blue-500/30 text-blue-300"
                : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
            )}
          >
            {showThinking ? <Eye size={14} /> : <EyeSlash size={14} />}
            Thinking {showThinking ? 'ON' : 'OFF'}
          </button>

          {/* History Button */}
          <button
            onClick={() => setIsHistoryOpen(!isHistoryOpen)}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-mono transition-colors",
              isHistoryOpen
                ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                : "bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200"
            )}
          >
            <SidebarSimple size={14} />
            History
          </button>

          {/* Save Chat Button */}
          {messages.length > 0 && (
            <button
              onClick={saveChat}
              disabled={isSaving}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200 text-xs font-mono transition-colors disabled:opacity-50"
            >
              <FloppyDisk size={14} />
              {isSaving ? 'Saving...' : 'Save'}
            </button>
          )}

          {/* New Chat Button */}
          {messages.length > 0 && (
            <button
              onClick={startNewChat}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border bg-zinc-900 border-zinc-700 text-zinc-400 hover:text-zinc-200 text-xs font-mono transition-colors"
            >
              <X size={14} />
              New
            </button>
          )}
        </div>
      </div>

      {geminiOnline === false && (
        <div data-testid="csto-offline-warning" className="bg-rose-500/10 border border-rose-500/20 rounded-xl px-4 py-3 flex items-start gap-3 mb-4 shrink-0">
          <Warning size={15} weight="duotone" className="text-rose-400 shrink-0 mt-0.5" />
          <div className="text-xs font-mono text-rose-400">
            <strong>Gemini is offline.</strong> To use the CSTO Advisor:
            <ol className="list-decimal ml-4 mt-1 space-y-0.5 text-rose-400/80">
              <li>Ensure you have internet connection.</li>
              <li>Ensure <code className="bg-rose-500/10 px-1 rounded">GEMINI_API_KEY</code> is set in the backend <code className="bg-rose-500/10 px-1 rounded">.env</code> file.</li>
            </ol>
          </div>
        </div>
      )}

      {/* Research Mode Info */}
      {isResearchMode && (
        <div className="bg-purple-500/10 border border-purple-500/20 rounded-xl px-4 py-3 flex items-start gap-3 mb-4 shrink-0">
          <Star size={15} weight="fill" className="text-purple-400 shrink-0 mt-0.5" />
          <div className="text-xs font-mono text-purple-400">
            <strong>Research Mode is ON.</strong> CSTO will include VOC/chemical research knowledge in responses.
            <p className="mt-1 text-purple-400/80">
              This helps with understanding compound signatures, chemical interactions, and agronomy research.
            </p>
          </div>
        </div>
      )}

      {/* Main content area with optional history sidebar */}
      <div className="flex flex-1 gap-3 min-h-0">
        {/* History Sidebar */}
        {isHistoryOpen && (
          <div className="w-64 shrink-0 bg-zinc-900/50 border border-zinc-800 rounded-xl overflow-hidden flex flex-col">
            <div className="p-3 border-b border-zinc-800 flex items-center justify-between">
              <h3 className="text-xs font-mono text-zinc-400 uppercase tracking-wider flex items-center gap-2">
                <Clock size={12} />
                Chat History
              </h3>
              <button
                onClick={() => setIsHistoryOpen(false)}
                className="p-1 rounded hover:bg-zinc-800 text-zinc-500"
              >
                <X size={12} />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-1">
              {chatHistory.length === 0 ? (
                <p className="text-xs text-zinc-500 text-center py-4">No saved chats</p>
              ) : (
                chatHistory.map((conv) => (
                  <div
                    key={conv.id}
                    className={cn(
                      "group p-2 rounded-lg cursor-pointer transition-colors",
                      currentConversationId === conv.id
                        ? "bg-emerald-500/10 border border-emerald-500/30"
                        : "bg-zinc-950/50 border border-zinc-800 hover:border-zinc-700"
                    )}
                  >
                    <div onClick={() => loadConversation(conv.id)}>
                      <p className="text-xs text-zinc-200 truncate">{conv.title}</p>
                      <p className="text-[10px] text-zinc-500 mt-0.5">
                        {conv.message_count} messages · {new Date(conv.updated_at).toLocaleDateString()}
                      </p>
                    </div>
                    <button
                      onClick={(e) => { e.stopPropagation(); deleteConversation(conv.id); }}
                      className="mt-1.5 opacity-0 group-hover:opacity-100 flex items-center gap-1 text-[10px] text-rose-400 hover:text-rose-300 transition-opacity"
                    >
                      <Trash size={10} />
                      Delete
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* Messages area */}
        <div className="flex-1 overflow-y-auto bg-zinc-900/50 border border-zinc-800 rounded-xl p-5 min-h-0">
          {messages.length === 0 && !isStreaming && (
            <div className="flex flex-col items-center justify-center h-full text-center py-8">
              <div className="w-14 h-14 rounded-full bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mb-4">
                <Robot size={28} weight="duotone" className="text-emerald-400" />
              </div>
              <h3 className="font-bold text-lg text-zinc-100 mb-1">Your CSTO is ready</h3>
              <p className="text-sm text-zinc-400 max-w-md mb-6 leading-relaxed">
                Ask me anything about sensor wiring, ML model training, plant disease VOC profiles, or Arduino code.
                I follow the MVP-first, micro-phases approach.
                {selectedScanIds.length > 0 && (
                  <span className="block mt-2 text-emerald-400">
                    I have context for {selectedScanIds.length} scan{selectedScanIds.length !== 1 ? 's' : ''} selected.
                  </span>
                )}
              </p>
              <div className="w-full max-w-lg space-y-2">
                {SUGGESTED.map((s, i) => (
                  <button
                    key={i}
                    data-testid={`suggested-prompt-${i}`}
                    onClick={() => sendMessage(s)}
                    disabled={isStreaming}
                    className="w-full text-left px-4 py-2.5 bg-zinc-950 border border-zinc-800 rounded-lg text-sm text-zinc-400 hover:border-emerald-500/50 hover:text-zinc-200 transition-colors disabled:opacity-50"
                  >
                    <Leaf size={11} weight="duotone" className="inline mr-2 text-emerald-500" />
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, i) => (
            <MessageBubble key={i} message={msg} forceShowThinking={showThinking} />
          ))}

          {isStreaming && (
            <StreamingBubble
              content={streamContent}
              thinking={streamThinking}
              isThinking={isThinking && !streamContent}
            />
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Input form */}
      <form
        onSubmit={handleSubmit}
        className="flex items-end gap-2 shrink-0"
        data-testid="chat-input-form"
      >
        <textarea
          ref={inputRef}
          data-testid="chat-input"
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(input); }
          }}
          disabled={isStreaming}
          placeholder={isStreaming ? 'CSTO is responding...' : 'Ask your CSTO anything — wiring, sensors, ML, phytopathology...'}
          rows={2}
          className="flex-1 bg-zinc-900 border border-zinc-800 rounded-xl px-4 py-3 text-sm font-mono text-zinc-100 resize-none focus:outline-none focus:border-emerald-500/50 focus:ring-1 focus:ring-emerald-500/30 transition-colors placeholder:text-zinc-600 disabled:opacity-50"
        />
        <button
          data-testid="csto-chat-submit-button"
          type="submit"
          disabled={!input.trim() || isStreaming}
          className="h-12 w-12 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl flex items-center justify-center transition-colors disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
        >
          {isStreaming
            ? <ArrowClockwise size={17} className="animate-spin" />
            : <PaperPlaneTilt size={17} weight="duotone" />
          }
        </button>
      </form>
      <p className="font-mono text-[10px] text-zinc-600 mt-1.5 text-center">
        Shift+Enter for new line · Enter to send
      </p>

      {/* Scan Picker Modal */}
      <ScanPicker
        isOpen={isScanPickerOpen}
        onClose={() => setIsScanPickerOpen(false)}
        selectedIds={selectedScanIds}
        onSelect={setSelectedScanIds}
        backendOnline={backendOnline ?? false}
      />
    </div>
  );
}
