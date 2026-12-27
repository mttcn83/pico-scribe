Pico Scribe v1.0.0
Read aloud, watch the words appear and review your take.

1. Extract the archive. Keep Pico Scribe.html and Nano.bin together.
2. Open Pico Scribe.html in a browser. If your phone shows a preview, use a browser that can run local HTML.
3. Select the included Nano.bin when asked. Keep it available while you use the page.
4. Choose a passage or add your own. Use A+ to enlarge it. Start recording when you are ready. For a saved recording use Open audio.
5. Stop to compare the words. Save any audio or text you want to keep before closing the page.

The 42 passages include Easy, Steady, Challenging and Advanced material. Read at your own pace. A difference can be something the model missed or something you said differently. The passage never goes into the recognizer.

Studio mic applies a low-frequency filter and gentle compression. It requests noise suppression, echo cancellation and automatic gain where the browser supports those features. Try reading the same passage with the switch on and off.

This is local English transcription. The browser needs WebAssembly SIMD and Web Audio. Permissions and speed depend on the device. If local microphone capture is blocked, import audio up to 10 minutes and 32 MB. Very long files use more browser memory. A slower device can take time to catch up after a phrase. Physical phone speed is unverified.

The model is 312.31 MB. The WebAssembly heap is 113.31 MB, plus a 10.19 MB layer buffer where supported. The browser and recording need additional memory. You can remove the ZIP after extracting it to avoid keeping two copies.

In desktop Brave with GPU acceleration disabled, this browser engine averaged 2.54× real time for inference across two runs of 36 clips. The separate native CUDA engine averaged about 177× real time on an RTX 5060 Laptop GPU, using 327 MB peak process RAM and 270 MB sampled dedicated GPU memory. Those measurements exclude the browser and use a different set of clips.

Pico Scribe is based on Cohere Labs Transcribe 2.0 Nano. See LICENSE, NOTICES.txt and licenses/ for terms, credits and changes.
