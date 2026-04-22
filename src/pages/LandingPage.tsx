// =========================================================================================
// GOOGLE CLOUD SHOWCASE: LANDING PAGE 
// =========================================================================================
// This component acts as the public-facing entry point for the Hackathon/Cloud Run 
// deployment. It intercepts the main `App.tsx` render cycle, preventing dual headers 
// and ensuring standard guests hit a pristine marketing showcase without accessing 
// the internal ML dashboard unless they explicitly click "Try Demo" -> "Simulate".
// =========================================================================================
import React, { useState, useEffect } from "react";
import { motion, AnimatePresence } from "motion/react";
import { Wind, BarChart3, ShieldCheck, ChevronRight, TrendingDown, Users, Globe, Radio, Zap, Heart, AlertCircle, Info, PlayCircle } from "lucide-react";

const SENSING_EVENTS = [
  { id: 1, type: "Health", label: "Paddy Growth", status: "Optimal", value: "98.2%", icon: Zap },
  { id: 2, type: "Warning", label: "Brown Planthopper", status: "Detected", value: "Low Risk", icon: AlertCircle },
  { id: 3, type: "Soil", label: "Fertilizer Level", status: "Stable", value: "0.024ppm", icon: Wind },
  { id: 4, type: "Growth", label: "Biomass Index", status: "Positive", value: "+4.1%", icon: TrendingDown },
];

const STEPS = [
  {
    title: "Point",
    icon: Radio,
    description: "Simply guide the sensor. No complex setups or hardware. This is technology that speaks the language of the farmer, not the engineer.",
    impact: "Removing the barrier between technology and tradition."
  },
  {
    title: "Scan",
    icon: Wind,
    description: "Sense listens to the air. It catches the subtle molecular whispers of your crops, identifying their needs before they show signs of stress.",
    impact: "Giving a voice to the voiceless field."
  },
  {
    title: "Know",
    icon: BarChart3,
    description: "Receive gentle coaching, not just data. Understand exactly how much your land can give, and precisely what it needs in return.",
    impact: "Restoring the dialogue between farmer and nature."
  }
];

const Tooltip = ({ children, text }: { children: React.ReactNode; text: string }) => {
  const [isVisible, setIsVisible] = useState(false);
  return (
    <div className="relative inline-block" onMouseEnter={() => setIsVisible(true)} onMouseLeave={() => setIsVisible(false)}>
      {children}
      <AnimatePresence>
        {isVisible && (
          <motion.div
            initial={{ opacity: 0, y: 10, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 5, scale: 0.95 }}
            className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 px-3 py-1.5 bg-lime text-black text-[10px] font-bold uppercase tracking-widest rounded whitespace-nowrap z-[100] shadow-xl shadow-lime/20 flex items-center gap-2 pointer-events-none"
          >
            <div className="absolute top-full left-1/2 -translate-x-1/2 w-2 h-2 bg-lime rotate-45 -translate-y-1"></div>
            <Info className="w-3 h-3" />
            {text}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

const FadeIn = ({ children, delay = 0, direction = "up" }: { children: React.ReactNode; delay?: number; direction?: "up" | "down" | "left" | "right" }) => {
  const initialVariants = {
    up: { opacity: 0, y: 30 },
    down: { opacity: 0, y: -30 },
    left: { opacity: 0, x: 30 },
    right: { opacity: 0, x: -30 }
  };
  
  return (
    <motion.div
      initial={initialVariants[direction]}
      whileInView={{ opacity: 1, x: 0, y: 0 }}
      viewport={{ once: true, margin: "-100px" }}
      transition={{ duration: 0.8, delay, ease: [0.21, 0.47, 0.32, 0.98] }}
    >
      {children}
    </motion.div>
  );
};

const Navbar = ({ onStart, onViewScanner }: any) => {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const handleScroll = () => setScrolled(window.scrollY > 50);
    window.addEventListener("scroll", handleScroll);
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  return (
    <nav className={`fixed top-0 left-0 right-0 z-50 flex justify-between items-center px-8 py-6 transition-all duration-500 ${scrolled ? 'bg-paper/90 py-4 border-b border-white/10 backdrop-blur-xl' : 'bg-transparent'}`}>
      <div className="flex items-center gap-3 group cursor-pointer">
        <div className="w-8 h-8 bg-lime rounded-full flex items-center justify-center group-hover:scale-110 transition-transform">
          <div className="w-4 h-4 bg-paper rounded-full"></div>
        </div>
        <span className="font-bold text-xl tracking-tighter text-white uppercase">SENSE <span className="font-light text-lime">by TUAI</span></span>
      </div>
      <div className="hidden md:flex items-center gap-8 text-[10px] font-bold uppercase tracking-widest text-slate-400">
        <a href="#technology" className="text-white border-b border-lime pb-1 hover:border-white transition-colors">Technology</a>
        <a href="#solutions" className="hover:text-white transition-colors">Smallholders</a>
        <a href="#hackathon-video" className="hover:text-white transition-colors">Hackathon</a>
        <a href="#impact" className="hover:text-white transition-colors">Mission</a>
        <button onClick={onViewScanner} className="px-6 py-2 bg-lime text-black font-bold rounded-none hover:bg-white transition-all">
          Launch App
        </button>
      </div>
    </nav>
  );
};

const Hero = ({ onStart, onViewScanner }: any) => {
  const [activeEvent, setActiveEvent] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setActiveEvent((prev) => (prev + 1) % SENSING_EVENTS.length);
    }, 4000);
    return () => clearInterval(interval);
  }, []);

  return (
    <section className="relative min-h-screen pt-32 lg:pt-40 grid lg:grid-cols-12 gap-8 items-center px-8 lg:px-20 overflow-hidden">
      {/* Background Pattern - Increased Opacity */}
      <div className="absolute inset-0 sensor-grid opacity-30 pointer-events-none"></div>

      <div className="col-span-12 lg:col-span-7 flex flex-col justify-center py-12 z-10">
        <motion.div 
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 1, ease: "easeOut" }}
        >
          <div className="inline-flex items-center gap-3 px-4 py-1.5 bg-slate-900/80 border border-lime/30 rounded-full w-max mb-6 backdrop-blur-md">
            <span className="w-2 h-2 bg-lime rounded-full animate-pulse shadow-[0_0_10px_#a3e635]"></span>
            <span className="text-[10px] uppercase tracking-widest text-lime font-bold">Malaysia Sensing Network Active</span>
          </div>
          <h1 className="text-6xl md:text-8xl serif-display leading-[0.95] tracking-tight text-white mb-8">
            The Digital <br/><span className="italic text-lime font-normal">Nose</span> of the Land.
          </h1>
          <p className="text-xl text-slate-400 max-w-xl leading-relaxed mb-10">
            Molecular empathy for the smallholder. We help you hear what your field is trying to say, so you can preserve your land for generations.
          </p>
          <div className="flex flex-wrap gap-4">
            <button onClick={onViewScanner} className="px-8 py-4 bg-lime text-black rounded-sm font-bold uppercase text-xs tracking-widest hover:bg-white transition-all flex items-center gap-2 group shadow-[0_0_20px_rgba(163,230,53,0.3)]">
              Enter Visualizer
              <ChevronRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </button>
            <button onClick={onStart} className="px-8 py-4 border border-slate-800 text-white rounded-sm font-bold uppercase text-xs tracking-widest hover:bg-slate-900 transition-all">
              Consult CSTO
            </button>
          </div>
        </motion.div>
      </div>

      <div className="col-span-12 lg:col-span-5 relative flex flex-col justify-center items-center z-10 min-h-[600px]">
        {/* Graphics Visibility: Increased background glow */}
        <div className="absolute w-[400px] h-[400px] bg-lime/20 rounded-full blur-[120px] pointer-events-none"></div>
        
        <div className="relative w-72 h-72 md:w-80 md:h-80 flex items-center justify-center">
          <motion.div 
            animate={{ scale: [1, 1.4], opacity: [0.3, 0] }}
            transition={{ duration: 2, repeat: Infinity }}
            className="absolute inset-0 border border-lime/40 rounded-full"
          ></motion.div>
          <motion.div 
            animate={{ scale: [1, 1.8], opacity: [0.1, 0] }}
            transition={{ duration: 3, repeat: Infinity, delay: 0.5 }}
            className="absolute inset-0 border border-lime/20 rounded-full"
          ></motion.div>

          <motion.div 
            animate={{ rotate: 360 }}
            transition={{ duration: 20, repeat: Infinity, ease: "linear" }}
            className="absolute inset-0 border border-white/10 rounded-full border-dashed"
          ></motion.div>
          
          <div className="relative w-48 h-48 bg-gradient-to-br from-lime via-lime to-emerald-600 rounded-full flex items-center justify-center overflow-hidden z-20 shadow-[0_0_50px_rgba(163,230,53,0.4)] group hover:scale-105 transition-transform duration-500">
            <div className="absolute w-full h-full opacity-30 bg-[url('https://www.transparenttextures.com/patterns/carbon-fibre.png')]"></div>
            <div className="flex flex-col items-center">
              <Radio className="w-12 h-12 text-black mb-1 animate-pulse" />
              <div className="text-black font-black text-2xl tracking-tighter text-center leading-none">TUAI<br/><span className="text-[10px] font-bold tracking-[0.2em]">SENSE</span></div>
            </div>
            <div className="absolute inset-0 bg-gradient-to-tr from-white/10 to-transparent pointer-events-none"></div>
          </div>

          <AnimatePresence mode="wait">
            <motion.div 
              key={activeEvent}
              initial={{ y: 20, opacity: 0, scale: 0.8 }}
              animate={{ y: 0, opacity: 1, scale: 1 }}
              exit={{ y: -20, opacity: 0, scale: 0.8 }}
              className="absolute -top-12 left-1/2 -translate-x-1/2 glass-card px-6 py-3 rounded-full z-30 flex items-center gap-3 whitespace-nowrap border-lime/40 border-2 shadow-2xl shadow-lime/20"
            >
              <div className="p-1.5 bg-lime rounded-full">
                {(() => {
                  const Icon = SENSING_EVENTS[activeEvent].icon;
                  return <Icon className="w-3 h-3 text-black" />;
                })()}
              </div>
              <div className="flex flex-col">
                <span className="text-[9px] text-slate-500 uppercase block tracking-widest font-bold">Malaysia Feed</span>
                <span className="text-sm font-bold text-white">{SENSING_EVENTS[activeEvent].label}: <span className="text-lime">{SENSING_EVENTS[activeEvent].value}</span></span>
              </div>
            </motion.div>
          </AnimatePresence>
        </div>

        <FadeIn delay={0.4}>
          <div className="mt-16 w-full max-w-sm relative z-20">
            <div className="glass-card rounded-2xl overflow-hidden border-lime/20 shadow-2xl backdrop-blur-xl">
              <div className="bg-slate-900/90 px-4 py-3 border-b border-white/5 flex justify-between items-center">
                <span className="text-[10px] font-bold uppercase tracking-widest text-lime flex items-center gap-2">
                  <span className="w-2 h-2 bg-lime rounded-full animate-ping"></span>
                  Node Feed [Northern Malaysia]
                </span>
                <span className="text-[10px] font-mono text-slate-500 tracking-tighter">v4.2.1_KL</span>
              </div>
              <div className="p-4 space-y-3">
                {SENSING_EVENTS.map((event, i) => (
                  <div 
                    key={event.id}
                    className={`flex items-center justify-between p-3 rounded-lg transition-all duration-700 ${i === activeEvent ? 'bg-lime/20 border border-lime/40' : 'opacity-30 filter grayscale'}`}
                  >
                    <div className="flex items-center gap-3">
                      <event.icon className={`w-5 h-5 ${i === activeEvent ? 'text-lime' : 'text-slate-500'}`} />
                      <span className="text-xs font-semibold text-white">{event.label}</span>
                    </div>
                    <span className={`text-[10px] font-mono font-bold ${i === activeEvent ? 'text-lime' : 'text-slate-500'}`}>{event.status}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </FadeIn>
      </div>

      <div className="hidden lg:flex absolute top-1/2 left-4 -translate-y-1/2 flex-col items-center gap-4 py-12">
        <div className="w-[1px] h-24 bg-slate-800"></div>
        <span className="vertical-label text-[10px] text-slate-600 tracking-[0.4em] font-bold uppercase" style={{ writingMode: 'vertical-rl' }}>Kedah Cluster 04</span>
        <div className="w-[1px] h-24 bg-slate-800"></div>
      </div>
    </section>
  );
};

const HowItWorks = () => (
  <section className="py-32 px-8 lg:px-20 bg-paper relative overflow-hidden">
    <div className="max-w-7xl mx-auto">
      <div className="text-center mb-24">
        <h2 className="text-xs font-bold uppercase tracking-[0.4em] text-lime mb-6">The Journey</h2>
        <p className="text-4xl md:text-6xl font-light tracking-tight text-white mb-6 leading-tight">Listening to your land in <span className="font-semibold text-lime italic serif-display">three steps.</span></p>
      </div>

      <div className="grid md:grid-cols-3 gap-12">
        {STEPS.map((step, i) => (
          <React.Fragment key={i}>
            <FadeIn delay={i * 0.2}>
              <div className="group relative">
                <div className="absolute -inset-4 bg-lime/10 rounded-3xl blur-2xl opacity-0 group-hover:opacity-100 transition-opacity"></div>
                <div className="relative glass-card p-10 rounded-3xl border-white/5 hover:border-lime/30 transition-all h-full">
                  <div className="w-16 h-16 bg-slate-900 border border-slate-800 rounded-2xl flex items-center justify-center mb-8 group-hover:bg-lime group-hover:text-black transition-all">
                    <step.icon className="w-8 h-8" />
                  </div>
                  <div className="text-lime text-xs font-bold uppercase tracking-[0.4em] mb-4">Step 0{i + 1}</div>
                  <h3 className="text-4xl font-semibold text-white mb-6 serif-display italic">{step.title}</h3>
                  
                  <div className="space-y-6">
                    <div>
                      <p className="text-slate-300 leading-relaxed font-light text-lg">{step.description}</p>
                    </div>
                    <div className="pt-6 border-t border-white/5 group-hover:border-lime/20 transition-colors">
                      <p className="text-lime/70 text-[10px] uppercase font-bold tracking-[0.2em] italic">{step.impact}</p>
                    </div>
                  </div>
                </div>
              </div>
            </FadeIn>
          </React.Fragment>
        ))}
      </div>
    </div>
  </section>
);

const FeatureCard = ({ icon: Icon, title, description, delay = 0 }: any) => (
  <FadeIn delay={delay}>
    <div className="p-8 border border-white/5 hover:border-lime/30 transition-all group glass-card h-full cursor-default">
      <div className="w-12 h-12 bg-slate-900 border border-slate-800 rounded-xl flex items-center justify-center mb-6 group-hover:bg-lime group-hover:text-black group-hover:-translate-y-1 transition-all duration-500">
        <Icon className="w-6 h-6" />
      </div>
      <h3 className="text-xl font-semibold mb-4 leading-tight text-white group-hover:text-lime transition-colors">{title}</h3>
      <p className="text-sm text-slate-400 leading-relaxed group-hover:text-slate-300 transition-colors">{description}</p>
    </div>
  </FadeIn>
);

const Technology = () => (
  <section id="technology" className="py-32 px-8 lg:px-20 border-y border-white/5 bg-paper relative overflow-hidden">
    <div className="absolute top-0 right-0 w-1/3 h-full bg-lime/5 blur-[120px] pointer-events-none"></div>
    <div className="max-w-7xl mx-auto relative z-10">
      <div className="grid lg:grid-cols-2 gap-20 items-end mb-20">
        <FadeIn direction="left">
          <div>
            <h2 className="text-xs font-bold uppercase tracking-[0.4em] text-lime mb-6">The Technology</h2>
            <p className="text-4xl md:text-5xl font-semibold tracking-tight leading-[1.1] text-white">
              Molecular precision <span className="serif-display italic font-normal text-lime">at scale</span>.
            </p>
          </div>
        </FadeIn>
        <FadeIn direction="right" delay={0.2}>
          <div className="space-y-6">
            <p className="text-lg text-slate-400 border-l-2 border-lime/30 pl-8 max-w-md italic serif-display font-light leading-relaxed">
              "We aren't just measuring the air; we are mapping the life-force of the farm through every chemical signature emitted."
            </p>
            <div className="flex gap-8 pl-8">
              <Tooltip text="Lab-grade accuracy in rugged field conditions">
                <div className="text-center cursor-help group">
                  <span className="block text-3xl font-bold text-white group-hover:text-lime transition-colors">99%</span>
                  <span className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Accuracy</span>
                </div>
              </Tooltip>
              <Tooltip text="Early detection window beats visual symptoms">
                <div className="text-center border-x border-white/10 px-8 cursor-help group">
                  <span className="block text-3xl font-bold text-white group-hover:text-lime transition-colors">4Hrs</span>
                  <span className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Early Warn</span>
                </div>
              </Tooltip>
            </div>
          </div>
        </FadeIn>
      </div>

      <div className="grid md:grid-cols-3 gap-6">
        <FeatureCard 
          icon={Wind} 
          title="Odometry Analysis" 
          description="Sensing chemical distress signals emitted by crops hours before physical symptoms appear. Our AI correlates VOC signatures with known plant states."
          delay={0.1}
        />
        <FeatureCard 
          icon={TrendingDown} 
          title="Molecular Pinpointing" 
          description="Localized detection means pinpoint chemical application, reducing fertilizer and pesticide costs by up to 30% for small-scale plots."
          delay={0.2}
        />
        <FeatureCard 
          icon={BarChart3} 
          title="Digital Sovereignty" 
          description="Farmers own their olfactory data logs. This transparent history secures digital farm-identity and facilitates micro-financing."
          delay={0.3}
        />
      </div>
    </div>
  </section>
);

const HackathonVideoSection = () => (
  <section id="hackathon-video" className="py-32 px-8 lg:px-20 bg-ink relative overflow-hidden flex flex-col items-center">
    <div className="absolute inset-0 bg-gradient-to-b from-paper to-ink h-48 opacity-50 blur-3xl pointer-events-none"></div>
    <div className="max-w-6xl w-full mx-auto relative z-10">
      <FadeIn>
        <div className="text-center mb-16">
          <h2 className="text-xs font-bold uppercase tracking-[0.4em] text-lime mb-6">Hackathon Showcase</h2>
          <p className="text-4xl md:text-5xl font-light tracking-tight text-white mb-6 leading-tight">
            See <span className="font-semibold text-lime italic serif-display">SENSE</span> in action.
          </p>
          <p className="text-slate-500 max-w-2xl mx-auto text-lg leading-relaxed">
            Watch our live demonstration and field tests from the recent hackathon finals. Experience the e-nose hardware bridging with our AI platform in real-time.
          </p>
        </div>
      </FadeIn>
      <FadeIn delay={0.2} direction="up">
        <div className="relative aspect-video w-full rounded-3xl overflow-hidden glass-card border border-white/10 shadow-2xl group cursor-pointer hover:border-lime/30 transition-colors">
          <div className="absolute inset-0 bg-slate-900/80 flex flex-col items-center justify-center z-10 transition-all duration-500 group-hover:bg-slate-900/60">
            <div className="w-20 h-20 bg-lime/20 rounded-full flex items-center justify-center mb-4 group-hover:scale-110 transition-transform duration-500">
              <PlayCircle className="w-12 h-12 text-lime group-hover:text-white transition-colors" />
            </div>
            <span className="text-sm font-bold uppercase tracking-[0.2em] text-lime">Play Demo Video</span>
          </div>
          <iframe 
            className="absolute inset-0 w-full h-full"
            src="https://www.youtube.com/embed/-q0r5q5x1vU?autoplay=0&rel=0&showinfo=0" 
            title="Sense by TUAI Hackathon Demo" 
            frameBorder="0" 
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
            allowFullScreen>
          </iframe>
        </div>
      </FadeIn>
    </div>
  </section>
);

const AudienceSection = () => (
  <section id="solutions" className="py-32 px-8 lg:px-20 bg-ink relative overflow-hidden">
    <div className="absolute inset-0 bg-gradient-to-b from-paper to-ink h-48"></div>
    <div className="max-w-7xl mx-auto relative z-10">
      <FadeIn>
        <div className="text-center mb-24">
          <h2 className="text-xs font-bold uppercase tracking-[0.4em] text-lime mb-6">Equity & Growth</h2>
          <p className="text-4xl md:text-6xl font-light tracking-tight text-white mb-6 leading-tight">Precision for the <span className="font-semibold text-lime italic serif-display">many.</span></p>
          <p className="text-slate-500 max-w-2xl mx-auto text-lg leading-relaxed">Bridging the technology gap to ensure that smallholder and industrial farmers grow together on a level sensing-field.</p>
        </div>
      </FadeIn>

      <div className="grid lg:grid-cols-2 gap-12">
        <FadeIn direction="left" delay={0.1}>
          <div className="glass-card p-12 rounded-3xl group hover:border-lime/40 transition-all duration-700 relative overflow-hidden h-full flex flex-col shadow-2xl hover:shadow-lime/5">
            <div className="absolute -top-24 -left-24 w-64 h-64 bg-lime/5 rounded-full blur-[80px] pointer-events-none group-hover:bg-lime/10 transition-all"></div>
            <div className="flex justify-between items-start mb-10">
              <div className="w-16 h-16 bg-slate-900 border border-slate-800 rounded-2xl flex items-center justify-center group-hover:bg-lime group-hover:text-black transition-all">
                <Users className="w-8 h-8" />
              </div>
              <Tooltip text="Community-driven support network">
                <span className="px-3 py-1 bg-slate-900 border border-slate-800 rounded-full text-[10px] font-bold uppercase tracking-widest text-slate-400 cursor-help">B2C / Smallholder Path</span>
              </Tooltip>
            </div>
            <h3 className="text-3xl font-semibold mb-6 text-white group-hover:text-lime transition-colors">Smallholder Prosperity</h3>
            <p className="text-lg text-slate-400 mb-8 leading-relaxed">
              Eliminating the "invisible tax" of inefficiency. We empower individual farmers with data that used to cost millions, accessible via any smartphone.
            </p>
            <ul className="space-y-4 mb-12 flex-grow">
              {['No hardware upfront costs', 'Micro-insurance integrated', 'Scent-based yield prediction', 'Instant harvest alerts'].map((item, i) => (
                <li key={i} className="flex items-center gap-3 text-sm text-slate-300">
                  <div className="w-1.5 h-1.5 bg-lime rounded-full" />
                  {item}
                </li>
              ))}
            </ul>
            <button className="w-full py-5 border border-slate-800 rounded-none hover:bg-white hover:text-black transition-all font-bold uppercase text-xs tracking-[0.2em] text-white">
              Explore Farmer Benefits
            </button>
          </div>
        </FadeIn>

        <FadeIn direction="right" delay={0.2}>
          <div className="glass-card p-12 rounded-3xl group border-lime/20 hover:border-lime/50 transition-all duration-700 relative overflow-hidden h-full flex flex-col shadow-2xl hover:shadow-lime/5">
            <div className="absolute -bottom-24 -right-24 w-64 h-64 bg-emerald-500/5 rounded-full blur-[80px] pointer-events-none group-hover:bg-emerald-500/10 transition-all"></div>
            <div className="flex justify-between items-start mb-10">
              <div className="w-16 h-16 bg-slate-900 border border-slate-800 rounded-2xl flex items-center justify-center group-hover:bg-lime group-hover:text-black transition-all">
                <ShieldCheck className="w-8 h-8" />
              </div>
              <Tooltip text="Enterprise compliance ready">
                <span className="px-3 py-1 bg-lime/10 border border-lime/20 rounded-full text-[10px] font-bold uppercase tracking-widest text-lime cursor-help">B2B / Industry Path</span>
              </Tooltip>
            </div>
            <h3 className="text-3xl font-semibold mb-6 text-white group-hover:text-lime transition-colors">Industry Governance</h3>
            <p className="text-lg text-slate-400 mb-8 leading-relaxed">
              Enterprise-grade reporting and governance. Monitor thousands of acres, ensure ESG compliance, and optimize supply chain resilience with precision networks.
            </p>
            <ul className="space-y-4 mb-12 flex-grow">
              {['ESG Reporting Dashboard', 'Supply Chain Transparency', 'Networked Sensor Fleets', 'Policy Compliance Logs'].map((item, i) => (
                <li key={i} className="flex items-center gap-3 text-sm text-slate-300">
                  <div className="w-1.5 h-1.5 bg-lime rounded-full" />
                  {item}
                </li>
              ))}
            </ul>
            <button className="w-full py-5 bg-lime text-black rounded-none hover:bg-white transition-all font-bold uppercase text-xs tracking-[0.2em]">
              Request Enterprise Demo
            </button>
          </div>
        </FadeIn>
      </div>
    </div>
  </section>
);

const ImpactProjection = () => {
  const [nodes, setNodes] = useState(1);
  
  const projectedYield = (nodes * 2.4).toFixed(1);
  const costSavings = (nodes * 450).toLocaleString();
  const familiesImpacted = (nodes * 8);

  return (
    <FadeIn direction="left" delay={0.2}>
      <div className="glass-card p-10 rounded-3xl border border-white/5 mb-12 relative overflow-hidden group">
        <div className="absolute top-0 right-0 p-8 opacity-10 group-hover:opacity-20 transition-opacity">
          <TrendingDown className="w-32 h-32 text-lime" />
        </div>
        
        <div className="relative z-10">
          <div className="flex items-center gap-4 mb-8">
            <div className="p-3 bg-lime rounded-xl">
              <Zap className="w-6 h-6 text-black" />
            </div>
            <div>
              <h4 className="text-white font-bold text-lg uppercase tracking-tight">Projected Impact</h4>
              <span className="text-[10px] uppercase tracking-widest text-lime font-bold">Interactive Model v1.0</span>
            </div>
          </div>

          <div className="mb-10">
            <div className="flex justify-between items-center mb-4">
              <label className="text-sm text-slate-300 font-medium">Nodes Deployed in Cluster</label>
              <span className="text-2xl font-bold text-lime italic serif-display">{nodes}</span>
            </div>
            <input 
              type="range" 
              min="1" 
              max="50" 
              value={nodes} 
              onChange={(e) => setNodes(parseInt(e.target.value))}
              className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-lime"
            />
            <div className="flex justify-between mt-2 text-[9px] uppercase tracking-widest text-slate-600 font-bold">
              <span>Single Farm</span>
              <span>Village Cluster</span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-6 pt-8 border-t border-white/5">
            <div>
              <span className="block text-2xl font-bold text-white mb-1">+{projectedYield}%</span>
              <span className="text-[9px] uppercase tracking-widest text-slate-500 font-bold leading-tight block">Yield<br/>Increase</span>
            </div>
            <div className="border-x border-white/10 px-6">
              <span className="block text-2xl font-bold text-white mb-1">${costSavings}</span>
              <span className="text-[9px] uppercase tracking-widest text-slate-500 font-bold leading-tight block">Input Cost<br/>Savings</span>
            </div>
            <div>
              <span className="block text-2xl font-bold text-white mb-1">{familiesImpacted}</span>
              <span className="text-[9px] uppercase tracking-widest text-slate-500 font-bold leading-tight block">Lives<br/>Improved</span>
            </div>
          </div>
        </div>
      </div>
    </FadeIn>
  );
};

const ImpactSection = () => (
  <section id="impact" className="py-32 px-8 lg:px-20 overflow-hidden relative">
    <div className="absolute bottom-0 left-0 w-1/3 h-full bg-emerald-900/10 blur-[120px] pointer-events-none"></div>
    <div className="max-w-7xl mx-auto flex flex-col lg:flex-row items-center gap-20 relative z-10">
      <div className="lg:w-1/2">
        <FadeIn direction="left">
          <h2 className="text-xs font-bold uppercase tracking-[0.4em] text-lime mb-6">Empathy & Action</h2>
          <p className="text-4xl md:text-5xl font-semibold tracking-tight leading-tight mb-8 text-white">
            Small farms, <span className="serif-display italic font-normal text-lime">global</span> heartbeat.
          </p>
          <p className="text-lg text-slate-400 mb-10 leading-relaxed max-w-lg">
            TUAI is more than a technology company. We believe that precision farming shouldn't be a luxury for the few. For every industrial node deployed, we subsidize a community network.
          </p>
        </FadeIn>
        
        <ImpactProjection />

        <div className="grid grid-cols-2 gap-12">
          <FadeIn direction="up" delay={0.3}>
            <div className="group cursor-default">
              <span className="block text-5xl font-bold text-white mb-2 group-hover:text-lime transition-colors">920+</span>
              <span className="text-[11px] font-bold uppercase tracking-widest text-slate-500">Paddy Fields Guided</span>
            </div>
          </FadeIn>
          <FadeIn direction="up" delay={0.4}>
            <div className="group cursor-default">
              <span className="block text-5xl font-bold text-white mb-2 group-hover:text-lime transition-colors">12</span>
              <span className="text-[11px] font-bold uppercase tracking-widest text-slate-500">Communities United</span>
            </div>
          </FadeIn>
        </div>
      </div>

      <div className="lg:w-1/2 relative group">
        <FadeIn direction="right" delay={0.2}>
          <div className="aspect-[4/5] md:aspect-square rounded-3xl overflow-hidden border border-white/10 p-4 glass-card relative shadow-2xl transition-all duration-700 group-hover:border-lime/30">
            <img 
              src="https://images.unsplash.com/photo-1560493676-04071c5f467b?q=80&w=1200&auto=format&fit=crop" 
              alt="Sustainable Farming Impact" 
              className="w-full h-full object-cover rounded-2xl grayscale group-hover:grayscale-0 transition-all duration-1000 scale-110 group-hover:scale-100"
              referrerPolicy="no-referrer"
            />
            <div className="absolute inset-4 bg-gradient-to-t from-paper/90 via-transparent to-transparent"></div>
            <div className="absolute bottom-10 left-10 right-10 group-hover:translate-y-[-5px] transition-transform duration-500">
              <span className="text-[10px] font-bold uppercase tracking-[0.3em] text-lime mb-2 block">Our Vision</span>
              <h3 className="text-3xl font-semibold text-white tracking-tight leading-tight serif-display">Sustainable resilience for the world's breadbaskets.</h3>
            </div>
          </div>
          <Tooltip text="Mission: Resilience through Olfactory Insight">
            <motion.div 
              animate={{ scale: [1, 1.1, 1], rotate: [0, 5, -5, 0] }}
              transition={{ duration: 6, repeat: Infinity }}
              className="absolute -top-10 -right-10 w-28 h-28 bg-lime rounded-full flex items-center justify-center text-black shadow-2xl shadow-lime/30 z-20 cursor-help hover:scale-110 transition-transform"
            >
              <Globe className="w-12 h-12" />
            </motion.div>
          </Tooltip>
        </FadeIn>
      </div>
    </div>
  </section>
);

const Footer = () => (
  <footer className="bg-paper text-slate-600 py-32 px-8 lg:px-20 border-t border-white/5 relative">
    <div className="max-w-7xl mx-auto grid md:grid-cols-4 gap-16 mb-24">
      <div className="col-span-2">
        <div className="flex items-center gap-3 mb-10">
          <div className="w-10 h-10 bg-lime rounded-full flex items-center justify-center shadow-lg shadow-lime/20">
            <Radio className="text-black w-5 h-5" />
          </div>
          <span className="font-bold text-2xl tracking-tighter text-white uppercase">SENSE <span className="font-light text-slate-500 text-xs align-middle ml-2">by TUAI</span></span>
        </div>
        <p className="max-w-md text-base leading-relaxed mb-10 text-slate-400 italic serif-display">
          Transforming the olfactory landscape of modern agriculture. Detecting signs of stress before they become signs of failure.
        </p>
        <div className="flex gap-6 text-white">
          <Tooltip text="Global Community">
            <div className="w-10 h-10 border border-white/10 rounded-full flex items-center justify-center hover:bg-lime hover:text-black transition-all cursor-pointer hover:-translate-y-1"><Users className="w-5 h-5"/></div>
          </Tooltip>
          <Tooltip text="Social Mission">
            <div className="w-10 h-10 border border-white/10 rounded-full flex items-center justify-center hover:bg-lime hover:text-black transition-all cursor-pointer hover:-translate-y-1"><Globe className="w-5 h-5"/></div>
          </Tooltip>
        </div>
      </div>
      <div>
        <h4 className="text-white text-[11px] font-bold uppercase tracking-[0.3em] mb-8">Navigation</h4>
        <ul className="space-y-5 text-sm font-medium uppercase tracking-widest text-[11px]">
          <li><a href="#technology" className="hover:text-lime transition-colors">Technology</a></li>
          <li><a href="#solutions" className="hover:text-lime transition-colors">Smallholders</a></li>
          <li><a href="#hackathon-video" className="hover:text-lime transition-colors">Hackathon</a></li>
          <li><a href="#impact" className="hover:text-lime transition-colors">Our Mission</a></li>
        </ul>
      </div>
      <div>
        <h4 className="text-white text-[11px] font-bold uppercase tracking-[0.3em] mb-8">Node Status</h4>
        <ul className="space-y-5 text-sm font-medium uppercase tracking-widest text-[11px] text-slate-400">
          <li className="flex items-center gap-3 flex-wrap">
              <span className="w-2 h-2 bg-lime rounded-full animate-pulse"></span>
              <span className="text-white">Field Node 09-A: Active</span>
          </li>
          <li>Odor Index: <span className="text-lime">STABLE</span></li>
          <li>Uplink: <span className="text-white">ENCRYPTED</span></li>
          <li className="pt-6 text-lime/50 font-mono text-[10px]">LOG_TS: {new Date().toLocaleTimeString()}</li>
        </ul>
      </div>
    </div>
    <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between items-center gap-10 pt-10 border-t border-white/5 text-[11px] uppercase font-bold tracking-[0.3em] text-slate-700">
      <div className="flex items-center gap-5">
        <span className="text-white/40 tracking-widest">GP-V4.1.2.9</span>
        <div className="w-16 h-[1px] bg-slate-800"></div>
        <span>© 2026 Sense by TUAI. All Rights Reserved.</span>
      </div>
      <div className="flex gap-10">
        <a href="#" className="hover:text-white transition-colors">Privacy</a>
        <a href="#" className="hover:text-white transition-colors">Ethics</a>
        <a href="#" className="hover:text-white transition-colors">Legal</a>
      </div>
    </div>
  </footer>
);

interface LandingPageProps {
  onStart?: () => void;
  onViewScanner?: () => void;
}

export default function LandingPage({ onStart, onViewScanner }: LandingPageProps) {
  return (
    <div className="min-h-screen bg-paper selection:bg-lime selection:text-black overflow-x-hidden scroll-smooth">
      <Navbar onStart={onStart} onViewScanner={onViewScanner} />
      <main>
        <Hero onStart={onStart} onViewScanner={onViewScanner} />
        <HackathonVideoSection />
        <HowItWorks />
        <Technology />
        <AudienceSection />
        <ImpactSection />
      </main>
      <Footer />
    </div>
  );
}
