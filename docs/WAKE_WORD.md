# Hello UniVerse wake phrase

The installed default is a local speech-recognition fallback. It detects a phrase at the start of recognized speech, keeps any trailing question and does not require a substitute wake word. It does not use a custom-trained classifier. The [openWakeWord project](https://github.com/dscripka/openWakeWord#training-new-models) provides a separate training workflow.

## Train a custom classifier

1. Use an isolated training environment on a machine with adequate memory. Open the upstream [automated training notebook](https://github.com/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb). Review its dataset and voice licenses before use. Training dependencies are separate from this device runtime.
2. Set the target phrase to **hello universe**, the exported model name to hello_universe, and generate varied synthetic examples using voices you are allowed to use. Include different speaking speeds, room noise and distances. Keep personal recordings local unless you explicitly consent to another workflow.
3. Include confusing negatives such as “hello university”, “the universe”, and everyday conversations. Keep separate evaluation voices and rooms. Follow the notebook to generate features, train, validate, and export an openWakeWord-compatible ONNX classifier.
4. Save the trusted classifier to backend/models/hello_universe.onnx. From the project root, with uv installed, run the following optional script. The model argument is relative to backend. The script adds the ONNX inference path and supporting feature models in the local environment. It does not set your active phrase.

```sh
bash backend/scripts/install_wakeword.sh models/hello_universe.onnx
```

5. If the smoke check succeeds set WAKE_WORD_MODEL_PATH=models/hello_universe.onnx in backend/.env and restart. The adapter feeds 1,280-sample 16 kHz windows. Whisper remains responsible for command transcription. Keep the configured phrase consistent with the classifier.
6. Compare false wakes per hour, misses out of repeated trials, wake-to-feedback latency and command truncation with and without speaker output. Adjust wake confidence and cooldown. Revert by clearing WAKE_WORD_MODEL_PATH and restarting.

The optional training, classifier dependencies and model adapter have not been validated with a real Hello UniVerse classifier. Do not substitute an unrelated pretrained model. No training job or paid compute has been started.
