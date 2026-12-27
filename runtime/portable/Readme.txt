Pico Scribe v1.1.0-preview.1
Read aloud, watch the words appear and review your take.

1. Extract the archive. Keep Pico Scribe.html and Nano.bin together.
2. Open Pico Scribe.html in a browser. If your phone shows a preview, use a browser that can run local HTML.
3. Select the included Nano.bin when asked. Keep it available while you use the page.
4. Choose a passage or add your own. Use A+ to enlarge it. Start recording when you are ready. For a saved recording use Open audio.
5. Stop to compare the words. Save any audio or text you want to keep before closing the page.

The 42 passages include Easy, Steady, Challenging and Advanced material. Read at your own pace. A difference can be something the model missed or something you said differently. The passage never goes into the recognizer.

Studio mic applies a low-frequency filter and gentle compression. It requests noise suppression, echo cancellation and automatic gain where the browser supports those features. Try reading the same passage with the switch on and off.

This is local English transcription. The browser needs WebAssembly SIMD and Web Audio. Permissions and speed depend on the device. If local microphone capture is blocked, import audio up to 10 minutes and 32 MB. Very long files use more browser memory. A slower device can take time to catch up after a phrase. Physical phone speed is unverified.

Speed divides the duration of unique audio processed by the time spent on recognition requests. Repeated previews add processing time and count each stretch of audio only once.

Wasm memory shows the WebAssembly linear allocation of 113.31 MB. The browser, recording and separate buffers need additional memory, including a 10.19 MB layer buffer where supported. The model is 312.31 MB. You can remove the ZIP after extracting it to avoid keeping two copies.

This version includes fine-tuned weights. Keep the HTML and Nano.bin from the same ZIP together. Older model files have different checksums.

This is the Latest preview. Use Stable v1.0.1 for production and for rollback.
https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1

Review names and spoken corrections. The preview has known regressions.
See the full per-dataset results and comparison with Stable at
https://github.com/mttcn83/pico-scribe/blob/v1.1.0-preview.1/OPEN_ASR.md

Pico Scribe is based on Cohere Labs Transcribe 2.0 Nano. See LICENSE, NOTICES.txt and licenses/ for terms, credits and changes.
