<img src="noprobllama.png" alt="" width="96" align="right">

# NoProbLlama

*No problem, Llama.*

**English** | [Deutsch](README.de.md)

NoProbLlama gets more out of your local AI models. Instead of trying start options one at a time by hand, you test them systematically: the **Optimize model** wizard measures the context size and the most important parameters one after the other, shows you the speed as curves and so guides you to the settings that make your model run as fast and as well as possible on your graphics card. It saves the best combination as a profile.

![Optimize model example: prompt and answer speed with the chosen settings as solid lines, the measurement from the start dashed, and the context size selection on the right](Bilder/en/result.png)

**Example:** Qwen3.6 35B-A3B, a MoE model, on an RTX 4070 with 12 GB. Dashed are the baseline values, solid is the result of **Optimize model**. At 110K of context, the model answers at 46.2 instead of 29.8 Tok/s and reads the prompt at 762 instead of 140 Tok/s, with no compromise on quality.

NoProbLlama is a Windows interface for [llama.cpp](https://github.com/ggml-org/llama.cpp). The program also estimates the memory needed before you start anything. For chatting, it has its own window that works without a browser and therefore saves VRAM. And as soon as the server is running, you can use the model directly in OpenCode.

![Main window with model selection, VRAM estimate, buttons and settings](Bilder/en/main_window.png)

## Why it is useful

On a graphics card with 8 to 16 GB, a few hundred MiB often decide whether a model runs smoothly. If part of it slips into system RAM, speed drops sharply. On top of that, `llama-server` has around a hundred start options, and which of them help depends on the model.

NoProbLlama mainly answers five questions:

- **Which settings are fastest for my model?** The Optimize model wizard measures that.
- **Does the model fit in my VRAM with this context?** You can see that before you start.
- **How much speed does more context cost me?** The context test measures that.
- **How do I keep as much VRAM and context as possible for the model?** That is what the lean chat window is for.
- **How do I use the model in OpenCode?** Choose the model, press Start, done.

## Features

### Optimize model

Start the wizard with the **Optimize model** button in the top bar. On the left, each step explains what the parameter means.

![Optimize model wizard: context test from 8K to 40K with charts, measurements and a recommended context size of 19K](Bilder/en/optimize.png)

1. **Context size (`-c`):** You set the range to measure, for example from 8k to 260k. The program places as many measuring points in it as you set (2 to 15, 7 by default), one of them at the estimated VRAM limit. The range is checked against the model's maximum: if "To" is above it, the program only measures up to the maximum and tells you so. You then see the speed and choose the size you want to use. The largest size without a noticeable loss of speed is preselected.
2. **Parameters that do not affect quality:** The program measures them one after the other. You decide on the micro-batch, it picks the others itself:
   - `-ub`: larger micro-batches read prompts faster but need more VRAM, and the gain shrinks with every step. Preselected is the smallest value that reads almost as fast as the best one without hurting answer speed. You can click another one, for example if 1,000 tok/s of prompt reading is enough for you and the VRAM should rather go to the expert cache. Two columns help: “VRAM more” shows how much extra a value needs compared with the smallest, “Prompt per 100 MiB” how much faster it reads per 100 MiB more than the next smaller one. With Qwen4 35B-A3B at 256K context, 512 still gave +116 tok/s per 100 MiB, 1024 +90 and 2048 already −22. Enter values in between, such as 640 or 768, below the table; they are measured and slot into the list. This step comes before the experts, because the micro-batch's compute buffer takes up VRAM and so helps decide the limit for the experts. If a MoE model does not fit completely into VRAM, all experts stay in RAM while measuring, so that no micro-batch runs into an overflow. If even 256 overflows, the step halves the micro-batch down to 32, but only as long as a smaller micro-batch can fix the overflow according to the measured slope. With Caveling 2 at 171K context, even `-ub 32` still needed 17.3 GB with 11.4 GB of free VRAM. The overflow there was not caused by the micro-batch, and the three measurements with 128, 64 and 32 are now skipped.
   - `-ncmoe`, MoE models only: first the program measures a safe value above the estimate. From its VRAM use and the size of each expert layer it calculates the limit at which model, context and micro-batch just fit into VRAM, and measures there and two layers above. Using the measured cost per layer, it then works its way to the real limit. With loop models such as Inkling 2, the looped layers cost hardly any VRAM on the GPU, because llama.cpp would otherwise copy their experts into the compute buffer anyway. With Inkling 2 Mini GSQ-RCO Q2_K_XL at 128K context this gave 47.5 instead of 34.2 tok/s with the same VRAM. Fewer layers in RAM would make VRAM overflow: Windows then moves the rest to RAM without an error message, and the speed collapses. The step marks such points and does not count them. If the model does not fit completely into VRAM, it also measures putting all experts into RAM (`-cmoe`), without and with the expert cache (`--moe-cache-mib`), sized from the VRAM that is free afterwards. The highest answer speed wins, or the value that uses less VRAM if the speed is nearly the same. With Kolibri 1.1 IQ4_XS, 16K context and 12 GB, the old value `-ncmoe 32` overflowed (27 tok/s, prompt reading 169 tok/s). The step measured 41 with 51.7 tok/s and chose `-cmoe` with a 6912 MiB cache: 76.5 tok/s, prompt reading 2267 tok/s. If the cache is at least 10 % faster than without it, the step then measures its hit rate: how often the graphics card finds an expert it needs already in the cache. For this, llama.cpp records with `LLAMA_MOE_CACHE_TRACE` which experts each token picks while the model answers four mixed tasks in code, German and English. The recording then runs through a copy of the cache logic from llama.cpp's `scripts/moe-cache-tune.py`, for many cache sizes up to all experts. After that the step measures up to two bigger caches for real: the size for 90 % hits and the largest one that fits. To make room for them, these measurements run at 16K context; your context choice stays. This takes about five minutes. With Qwen4 35B-A3B Q4_K_S the cache hit 80 % with 2816 MiB (58.9 tok/s), 91 % with 5376 MiB (71.5 tok/s) and 95 % with 7424 MiB (78.7 tok/s). So a bigger cache still adds a good third more speed there; at 256K context the KV cache takes that space. If the rate is already at 90 % or more, more cache hardly pays off. At 30 % or less it keeps reloading, then a smaller quantization helps more. The full curve is in `experten_cache.txt` in the run's folder. For loop models such as Inkling 2, whose middle layers run several times per token, the step measures `-ot` instead: the experts of the outer layers go to RAM first, the looped ones stay in VRAM where possible. With Inkling 2 Mini (Q4_K_M) on 12 GB, this gave 34.6 instead of 27.4 Tok/s compared with `-ncmoe` and the same number of layers. If not even the looped layers fit completely into VRAM, the step also measures without op offload (`--no-op-offload`, shown as "CPU computes" in the table). With op offload, llama.cpp copies the experts of looped layers in RAM into the compute buffer, which costs as much VRAM as the layers themselves. Without it, the CPU computes them, and the freed space goes to looped layers on the GPU. With Caveling 2 Mini Q4_K_M at 171K context, the need with all experts in RAM dropped from 16.2 to 8.6 GB, and with 4 looped layers on the GPU the speed rose from 19.3 to 24.7 Tok/s. The CPU then reads long prompts more slowly (Inkling 2 Q2_K_XL: 198 instead of 357 Tok/s), so the step does not pick almost equally fast points that read the prompt much more slowly. It does not measure an expert cache for loop models: with Caveling 2 it slowed things down (13.2 instead of 18.3 Tok/s). If experts are in RAM and the load mode is empty, the program starts llama-server with `-lm none`, provided the experts fit into free RAM with 4 GB to spare. They then sit firmly in RAM from the start, instead of being read from the file on first use and dropped again under memory pressure. With Kolibri IQ4_XS, the speed stayed at a steady 30 tok/s this way; with mmap it varied between 24 and 33 tok/s depending on memory.
   - `-t`, only when part of the model computes on the CPU (experts in RAM, or a model that does not fully fit in VRAM): automatic and several thread counts are measured. Automatic stays unless something is at least 2% faster. The step can be deselected before starting, and it is deselected by default for MoE models, where it brings little.
   - `--spec-type`: New and repeated text are measured. It picks the fastest on repeated text that costs new text at most 5%. If a draft belongs to the model (MTP layers in the model, an MTP head or a draft model such as DSpark), it is active from the start. That way its VRAM is already included in the micro-batch and expert measurements, and the layout does not overflow later. This step then compares it with `none` and N-gram.
   For every measuring point the program reads from the llama-server log how much VRAM the server allocates: weights, KV cache, compute buffers and draft, plus the expert cache. If that is more than was free before the start, the point shows as “VRAM overflowed” in the table and does not count as a result, because Windows silently moves the rest to RAM and the speed collapses. With Inkling 2, for example, the compute buffer grows with micro-batch times context: at 256K and `-ub 1024`, llama.cpp tried to allocate 57 GB.
3. **Parameters that can affect quality (optional):** `-ctk` and `-ctv`. Here you decide yourself what to measure and which value to use. If you do not want to risk any loss of quality, simply skip this part.
   Why use a smaller KV cache at all? It barely changes the speed, as the speed measurements for K and V show. But it takes up less VRAM: with q8_0 the context needs about half the space of f16, with q4_0 about a quarter. You can use the freed VRAM for more context, or more of the model fits on the graphics card. For MoE models these are extra experts, and then the model often answers much faster. Because the experts are distributed before this part, save the profile and run **Optimize model** again to get that benefit.
   How much a type changes the answers is checked by the **KV quality** step. The model reads three sections of 16K tokens from this program's manual and code with `llama-perplexity`. In the first pass K and V are set to f16, then bf16, q8_0 and optionally q4_0 follow. The KL divergence shows how far the probabilities for the next token drift from the first pass. bf16 serves as the yardstick: it does not quantize, it only rounds a little more coarsely. Anything that does not drift further changes the answers no more than ordinary numerical noise. The table also shows how much VRAM each type saves at the chosen context size and recommends the most economical type without quality loss. The rating then also appears next to each value in the speed steps. For Qwen4 35B-A3B, Kolibri 1.1 and Nanbeige 4.3, q8_0 for K and V was at the level of bf16, for Nanbeige q4_0 was clearly above. The test takes 10 to 25 minutes depending on the model and temporarily needs a few GB of disk space for the comparison file.
4. **Result:** Finally, the program measures the context sizes once more, this time with all chosen settings. The chart shows this measurement as a solid line and the one from the start dashed in a darker shade, at the same context sizes. If a size is missing from the start, such as a new VRAM limit after smaller KV types, the program measures it with the baseline values. This way you see for every context size what your settings bring. You choose the size on the right, and below it are the start command and the button to save everything as a profile with the name of the model. The profile is then available in the main window too. All sizes from the start are measured again, which takes a few minutes.

The example at the top shows the MoE model Qwen3.6 35B-A3B (Q6_K) on an RTX 4070 with 12 GB, with the quality part skipped. With the baseline values, speed drops above 47K of context. With `-ncmoe 30`, `-ub 2048` and `ngram-mod`, however, the answer holds at around 46 Tok/s up to 110K. At 110K it rises from 29.8 to 46.2 Tok/s and prompt reading from 140 to 762 Tok/s, at 81K from 36.1 to 46.1 and from 147 to 1,105 Tok/s. No quality is lost for this. At the very top, at 262K, the baseline measurement answers a little faster. There, each context size had its own distribution of the experts at the start, while the result uses a fixed `-ncmoe 30`.

The individual steps can also reveal a lot. In the same run, `-ncmoe 30` instead of 28 raised prompt reading at 81K from 278 to 545 Tok/s and the answer from 31.4 to 46.3 Tok/s. `-ub 2048` instead of 512 then doubled prompt reading again to 1,095 Tok/s. In a run with Hermes 4 14B, `ngram-simple` raised the speed on repeated text from 53 to 1,011 Tok/s, without slowing down new text. In another run with Hermes 3 8B (Q6_K), the answer fell to 1.9 Tok/s at 47K of context with `-ctk f16`, and reached 67 Tok/s with `q8_0`.

**Good to know:**

- You can use the list on the left to go back to an earlier step at any time and click a different value there. When you return to the result, it is measured again with the new selection. The program does not repeat the steps in between. Their recommendations can shift, though, if a change leaves more or less VRAM free. For that, every earlier step has a **Measure again from here** button, which measures all later steps once more.
- Each step saves its chart and measurements to `kontext_tests/optimierung/` right away. What was measured stays saved even if you cancel. In the **Optimization history** tab you can look at every earlier run: choose a run, then click step by step through all measurements, from the context via `-ub` and speculation to the result. From there you can also use a run as a profile or delete it. A run with its measurements takes only a few KB, plus the charts. You can still continue a run via **Optimize model**.
- If a server is running, it is stopped for the measurements and restarted afterwards.
- Every measuring point reloads the model. In the tests, a full run took just under 10 minutes with Hermes 4, and a good 12 minutes with a 26 GB MoE model and a shortened context list. The time for your decisions comes on top. Prompt reading and the answer now end after about 10 seconds each. So even a point where VRAM overflows, and reading would otherwise take over a minute, costs hardly more time than the others. With a 26 GB MoE model, the result step took just under 5 minutes for 8 context sizes. The column **Load · prompt · answer s** shows for each point where its time goes. With large models, loading is usually the biggest part. A measuring point first warms the model up with a short prompt, then measures the answer and reads the long prompt last. That way the server is stopped right after, and nobody waits for it to finish the batch it started.
- Each point is measured only once, so differences of a few percent can be chance.
- Copying code shows the best case for `--spec-type`. In everyday use the gain is smaller, because text repeats exactly less often.

### Setting parameters by hand

- **All important options:** 95 `llama-server` options in 5 tabs, with the most effective ones at the top.
- **A rating for every option:** Dots show how strongly it can affect speed, quality and memory. The `?` next to it explains the option. The dots are a rough guide, not measurements for each individual model.
- **Model data:** The program reads layers, experts and context sizes directly from the GGUF file, without loading the model.
- **Automatic suggestions:**
  - Speculative decoding (`--spec-type auto`) is chosen to suit the model.
  - For MoE models, the program calculates how many expert layers fit in VRAM. You can apply the suggestion with one click.
- **Warnings:** The program warns you about missing model parts, options without effect, a context above the training value or a server on the network without an API key, for example.
- **Profiles:** Settings can be saved and loaded again. You can copy the finished start command at any time.

### Estimating memory needs

- **VRAM estimate:** It adds up the model, context and extras and compares the sum with the free VRAM. It also shows the context size up to which everything fits. For the context, it takes the configured data types into account (for example `-ctk q8_0`).
- **Context table:** It shows how much memory different context sizes take up for the selected model.
- **VRAM check:** It shows which programs are currently using graphics memory and how much of it can be freed. It does not stop any programs, that is up to you.

The estimate can be off: in the measurements so far by up to about 300 MiB, and by more with MoE models.

### Individual measurements

![Context test: prompt speed and answer speed across seven context sizes, with measurements and the estimated VRAM limit](Bilder/en/context_test.png)

The example shows Hermes 4 14B (IQ4_XS) on an RTX 4070 with 12 GB: up to about 19,000 tokens of context, the answer speed stays at around 54 Tok/s. Above that, VRAM gets tight, and at 40,960 tokens it is only 22.3 Tok/s.

- **Speed test:** Start it with the button in the tab of the same name. On the running server, it measures how fast the model reads a prompt of up to 8,000 tokens and how fast it answers. Prompt reading and the answer end after about 10 seconds each, so the whole test usually takes 10 to 25 seconds. The results are saved in the history.
- **Context test:** It restarts the server for each selected context size and measures both values. Prompt reading and the answer end after about 10 seconds each, because the speed has settled by then. The result appears as two charts on top of each other and is saved as an image. This shows you at which context size the speed drops.

### Built-in chat window

![Chat window with context bar, collapsed thoughts and a button for compacting](Bilder/en/chat.png)

You need neither a browser nor a coding agent to chat. The chat window talks directly to the server, which saves in two ways:

- **VRAM:** A browser uses graphics memory. In one measurement, Chrome with all its open tabs used 140 to 205 MiB, while Windows reports 0 MiB for the chat window. This is mainly worthwhile on small cards, when the model only just fits and you close the browser completely for it. The answer speed was the same with and without the window.
- **Context:** Coding agents like OpenCode or Open Interpreter send their instructions and tool descriptions with every message. With OpenCode, 7,000 to 8,000 tokens were already in use after the first message. With a context of 8,192 tokens, that leaves hardly anything. In the chat window, a short first question costs about 30 tokens.

In the chat window you can also:

- read answers as they are written, with Markdown, tables and code blocks you can copy
- read formulas (as Unicode text, not as real typesetting)
- set thinking in levels and expand the thoughts when you want to see them
- attach text files, and images if the model can read them. That needs a multimodal projector (`--mmproj`). The projector sits in RAM so the VRAM stays free for the model. Images still work, reading them just takes a bit longer. Tick “into VRAM” to read images faster. If you don't need images at all, tick “don't load”: the file stays filled in but is not loaded.
- edit messages, regenerate answers, set a system prompt and change the font size
- **dictate** questions (off by default): the **Dictate** switch shows a record button. whisper.cpp transcribes the recording, and the text lands in the input field, where you can still change it before sending. Whisper only runs during transcription and uses no VRAM otherwise.
- drag the input field larger for longer texts and scroll inside it
- see the context in use as a colored bar with exact numbers
- **compact** the chat: at the press of a button, the model summarizes the chat so far, and a hint shows you when this is worthwhile. The old history stays readable, and you can undo the step. A summary can lose or distort details, so it is worth taking a look at it.

### System prompt for all programs

In the **Chat & Server** tab, you can enter a text or Markdown file under **System prompt (file)**, similar to a CLAUDE.md. Its content then comes before every conversation, in the chat window as well as in the web UI and in OpenCode. llama-server has no option of its own for this, so NoProbLlama builds the text into the model's chat template on start. If a program sends its own system prompt, it follows right after. Changes to the file apply after restarting the server.

### Connecting OpenCode

As soon as the server is running, you can use the model in OpenCode without adjusting the configuration yourself. NoProbLlama adds the server as a provider in `~/.config/opencode/opencode.json`, setting the context size and a suitable output limit. Your other entries stay unchanged, and the previous file is backed up as `.bak`. If OpenCode Desktop is open, it picks up the change without a restart.

### Language

The interface is available in English and German. On first start, it follows the Windows language: German on a German Windows, otherwise English. You can change it at the top right of the main window under **Sprache / Language**. The program restarts to apply it.

To add another language, copy `lang/en.json`, name the copy after the language code (for example `lang/fr.json`) and translate the values. The German keys stay unchanged, and placeholders like `{name}` have to stay in place. The file appears in the selection by itself on the next start. Anything not yet translated is shown in German.

The test texts of the measurements stay the same in every language, so that results remain comparable.

## Requirements

- **Windows.** Tested with Windows 11. The program uses Windows functions and therefore does not run on other systems.
- **Python 3 with Tkinter.** Tested with Python 3.13.
- **llama.cpp** as a [Windows release](https://github.com/ggml-org/llama.cpp/releases): with the CUDA runtime for NVIDIA cards, for AMD cards as a Vulkan build, for example. Tested with builds 12054 and 12323 (CUDA). Options can change in newer builds. With **Update…** next to the llama.cpp folder, the program downloads the newest build from GitHub, checks its checksum and puts it next to the previous one, which stays. The variant follows the graphics card: CUDA for NVIDIA, Vulkan for AMD and Intel, otherwise the processor-only build. If a variant is already set, such as ROCm for a newer Radeon card, it stays with that one.
- **Models** in GGUF format.
- **[Strata](https://github.com/Niko1221/Strata)** (optional): **Start Strata** runs the start script Strata creates (`run-<model>.bat`, chosen on the first click, changed with **…** next to it). The settings stay in Strata's own config, the output shows in the log, and **Open web UI** leads to Strata's page. Optimizing and the context test are locked while Strata runs, because it uses VRAM.
- **whisper.cpp** (optional) for dictation: the [Windows release](https://github.com/ggml-org/whisper.cpp/releases), the CUDA variant for NVIDIA cards, plus a model such as `ggml-large-v3-turbo-q8_0.bin`. The program expects `whisper-cli.exe` under `%LOCALAPPDATA%\Programs\whisper.cpp` and the model in the model folder under `whisper\`. Tested with build b5454.
- **matplotlib** (optional) for the charts. Without the package, all measurements still run, and the values just appear in the table.

```bash
py -m pip install matplotlib
```

NoProbLlama was developed and tested with an RTX 4070 with 12 GB, mainly with Hermes 3, Hermes 4 and Qwen. Other NVIDIA cards should work the same way. AMD cards have not been checked on real hardware so far. The program only controls `llama-server`, but without `nvidia-smi` the totals in the VRAM check and the VRAM values in the measurements are missing. With several graphics cards, the estimate uses the first device reported.

## Getting started

```bash
git clone https://github.com/Atlan160/NoProbLlama.git
```

1. Double-click `Run_NoProbLlama.bat`.
2. Choose the llama.cpp folder and the model folder at the top.
3. Select a model and look at the VRAM estimate.
4. Press **Optimize model** to find suitable settings. You can also press **Start** right away and then use **Chat** or **Open web UI**.

## Where your data is stored

Everything stays on your computer, in the program folder:

| File | Contents |
|---|---|
| `llama_starter_config.json` | Paths, profiles, measurements, language |
| `llama_chats.json` | Your chats in plain text |
| `kontext_tests/` | Images of the context tests and results of Optimize model |

These files are listed in `.gitignore` and do not end up in the repository.

## Project files

| File | Purpose |
|---|---|
| `noprobllama.py` | Main window, server start, estimates, measurements |
| `llama_optimize.py` | Optimize model wizard |
| `llama_chat.py` | Chat window |
| `llama_options.py` | `llama-server` options with rating and explanation |
| `llama_plot.py` | Charts of the measurements |
| `llama_lang.py` | Language selection and translation |
| `llama_dictate.py` | Recording and transcription for dictation |
| `llama_kvq.py` | KV quality in the optimizer: KL divergence of the KV cache types with `llama-perplexity` |
| `llama_loop.py` | Loop models: offload order and `-ot` expression |
| `llama_update.py` | llama.cpp update from GitHub, matching the graphics card |
| `llama_strata.py` | Start and stop Strata |
| `lang/en.json` | English texts |

## License

[MIT](LICENSE): You may freely use, change and distribute the program. The copyright notice with the author's name must be kept.
