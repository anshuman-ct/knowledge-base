"use client";

import React, { useState, useEffect, useRef } from "react";
import { Volume2, VolumeX, Loader2 } from "lucide-react";

interface ReadAloudButtonProps {
  text: string;
}

export default function ReadAloudButton({ text }: ReadAloudButtonProps) {
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "generating" | "playing">("idle");
  const [error, setError] = useState<string | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<number>(0);
  
  const workerRef = useRef<Worker | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const audioSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const chunksRef = useRef<string[]>([]);
  const currentChunkIndex = useRef(0);
  const accumulatedAudioRef = useRef<Float32Array[]>([]);
  const samplingRateRef = useRef<number>(0);
  const isCancelledRef = useRef<boolean>(false);
  
  useEffect(() => {
    workerRef.current = new Worker(new URL("../utils/ttsWorker.ts", import.meta.url), {
      type: "module",
    });

    workerRef.current.onmessage = (e) => {
      const { status: msgStatus, audio, sampling_rate, error: msgError, progress } = e.data;
      
      if (msgStatus === "error") {
        setError(msgError);
        setStatus("idle");
      } else if (msgStatus === "progress") {
        setDownloadProgress(Math.round(progress));
      } else if (msgStatus === "ready") {
        setStatus("ready");
        generateNextChunk();
      } else if (msgStatus === "complete") {
        if (isCancelledRef.current) return;
        
        accumulatedAudioRef.current.push(audio);
        if (samplingRateRef.current === 0) samplingRateRef.current = sampling_rate;
        
        currentChunkIndex.current += 1;
        if (currentChunkIndex.current >= chunksRef.current.length) {
          playAllAudio();
        } else {
          generateNextChunk();
        }
      } else if (msgStatus === "loading") {
        setStatus("loading");
      }
    };

    workerRef.current.onerror = (e) => {
      console.error("Worker failed to load or encountered an error:", e);
      setError("Worker initialization failed. (Is it still installing?)");
      setStatus("idle");
    };

    return () => {
      workerRef.current?.terminate();
      stopAudio();
    };
  }, []);

  const initAndPlay = () => {
    if (status === "loading") return; // Prevent double-clicks while downloading the model
    
    if (status === "playing" || status === "generating") {
      isCancelledRef.current = true;
      stopAudio();
      setStatus("ready");
      return;
    }
    
    isCancelledRef.current = false;
    
    // Process the text to be read
    // 1. Remove code blocks entirely as they sound like gibberish
    let processableText = text.replace(/```[\s\S]*?```/g, '');
    // 2. Remove inline code and markdown symbols but keep text inside
    processableText = processableText.replace(/[*_~`]/g, '');
    
    // Split by sentences for chunking, keeping chunks around manageable sizes
    const sentences = processableText.match(/[^.!?\n]+[.!?\n]+/g) || [processableText];
    chunksRef.current = sentences.map(s => s.trim()).filter(s => s.length > 0);
    currentChunkIndex.current = 0;
    accumulatedAudioRef.current = [];
    samplingRateRef.current = 0;
    
    if (chunksRef.current.length === 0) return;

    if (status === "idle") {
      setDownloadProgress(0);
      workerRef.current?.postMessage({ type: "init" });
    } else {
      generateNextChunk();
    }
  };

  // Necessary to keep reference stable inside generateNextChunk
  const generateNextChunk = () => {
    if (currentChunkIndex.current >= chunksRef.current.length) {
      setStatus("ready");
      return;
    }
    
    setStatus("generating");
    workerRef.current?.postMessage({
      type: "generate",
      text: chunksRef.current[currentChunkIndex.current]
    });
  };

  const playAllAudio = () => {
    if (accumulatedAudioRef.current.length === 0) {
      setStatus("ready");
      return;
    }
    
    const sampleRate = samplingRateRef.current;
    
    if (!audioContextRef.current) {
      audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate });
    }
    
    const audioContext = audioContextRef.current;
    
    if (audioContext.state === 'suspended') {
      audioContext.resume();
    }

    const totalLength = accumulatedAudioRef.current.reduce((acc, arr) => acc + arr.length, 0);
    const combinedAudio = new Float32Array(totalLength);
    let offset = 0;
    for (const arr of accumulatedAudioRef.current) {
      combinedAudio.set(arr, offset);
      offset += arr.length;
    }
    
    const audioBuffer = audioContext.createBuffer(1, totalLength, sampleRate);
    audioBuffer.getChannelData(0).set(combinedAudio);
    
    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioContext.destination);
    
    source.onended = () => {
      setStatus("ready");
    };
    
    audioSourceRef.current = source;
    source.start(0);
    setStatus("playing");
  };

  const stopAudio = () => {
    if (audioSourceRef.current) {
      audioSourceRef.current.stop();
      audioSourceRef.current.disconnect();
      audioSourceRef.current = null;
    }
    setStatus("ready");
  };

  return (
    <button
      onClick={initAndPlay}
      className={`flex items-center gap-2 px-4 py-2 rounded-lg font-medium transition-all ${
        status === "playing" || status === "generating"
          ? "bg-primary text-primary-foreground shadow-sm hover:bg-primary/90"
          : "bg-muted hover:bg-muted/80 text-foreground"
      } ${error ? "border-red-500 border text-red-500" : ""}`}
      title={error || "Read Aloud"}
    >
      {status === "loading" || status === "generating" ? (
        <Loader2 className="w-4 h-4 animate-spin" />
      ) : status === "playing" ? (
        <VolumeX className="w-4 h-4" />
      ) : (
        <Volume2 className="w-4 h-4" />
      )}
      <span className="hidden sm:inline">
        {status === "loading" ? (downloadProgress > 0 ? `Downloading Model... ${downloadProgress}%` : "Connecting...") : 
         status === "generating" ? "Generating Audio..." :
         status === "playing" ? "Stop Reading" : 
         error ? "TTS Error" : "Read Aloud"}
      </span>
    </button>
  );
}
