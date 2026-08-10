import { KokoroTTS } from "kokoro-js";
import { env } from "@huggingface/transformers";

env.allowLocalModels = false;
env.useBrowserCache = true;

let tts: any = null;

self.addEventListener('message', async (event) => {
  const { type, text } = event.data;
  
  if (type === 'init') {
    try {
      if (!tts) {
        self.postMessage({ status: 'loading' });
        const model_id = "onnx-community/Kokoro-82M-v1.0-ONNX";
        
        const progress_callback = (data: any) => {
          if (data.status === 'progress') {
            // data.progress is a percentage from 0 to 100
            self.postMessage({ status: 'progress', progress: data.progress, file: data.file });
          }
        };

        try {
          // Attempt WebGPU first for speed
          tts = await KokoroTTS.from_pretrained(model_id, {
            dtype: "fp32",
            device: "webgpu",
            progress_callback 
          });
        } catch (gpuError: any) {
          console.warn("WebGPU initialization failed, falling back to WASM (CPU):", gpuError);
          // Fallback to WebAssembly (CPU)
          tts = await KokoroTTS.from_pretrained(model_id, {
            dtype: "q8", // q8 is faster/smaller for CPU
            device: "wasm",
            progress_callback
          });
        }
      }
      self.postMessage({ status: 'ready' });
    } catch (error: any) {
      console.error("TTS Init Error:", error);
      self.postMessage({ status: 'error', error: error?.message || String(error) });
    }
  } else if (type === 'generate') {
    try {
      if (!tts) {
        throw new Error("TTS model is not initialized yet.");
      }
      self.postMessage({ status: 'generating' });
      // Clean up markdown text for speech
      const cleanText = text.replace(/[\*\_#`~]/g, '').trim();
      
      const out = await tts.generate(cleanText, {
        voice: "af_heart" // Highly rated default female voice
      });
      self.postMessage({
        status: 'complete',
        audio: out.audio,
        sampling_rate: out.sampling_rate
      });
    } catch (error: any) {
      console.error("TTS Generate Error:", error);
      self.postMessage({ status: 'error', error: error.message });
    }
  }
});
