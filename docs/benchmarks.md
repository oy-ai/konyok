# Benchmarks

Everything here ran on a Mac Studio with an M5 Ultra and 512 GB, unless a section says otherwise. Nobody outside the project
has repeated these runs yet. If you do, please send us your numbers and the exact commands.

## Many requests at once

This section was measured with 0.1.0. We repeated three rows with 0.1.1 on 30 December 2026, two server starts each, total with prompt
time included: one request alone gets 192 tokens per second instead of 172, 8 requests get 420 (0.1.0: 422) and 64 requests 1,033
(0.1.0: 1,036).

<!-- bench:settings -->
The model is Qwen4-35B-A3B in UD-Q4_K_XL. We compared konyok 0.1.0 with llama.cpp 1.2.0 (commit 7b923e60a) on 2026-12-27. The measured program prints commit 14ff085e46c7 with `--version`. Our runs without MTP are from build 2312480e06a9, earlier the same day and before our last change to attention. Such a commit is from our internal repository, and you will not find it in the public one. The program in the release differs from build 14ff085e46c7 in how it reads long prompts, and Qwen4 takes about 1.6 seconds longer to load. The prompts here are too short for the first change. We ran the release twice as a check. It reached 1,050 tokens per second in total and 1,566 for decode only with 64 requests, and 170 and 177 with one.

Every request asks for 256 tokens. The servers had 32 slots for 1 to 32 requests and 64 slots for 64 requests, with 4,096 tokens of context each. llama.cpp with MTP ran with `--spec-draft-n-max 1`. Everything else is the default of each engine.

The model file comes in two parts. On 7 December 2026 the publisher replaced the first one, and only the MTP head in it is different. So we measured everything that uses MTP in this section again. The runs without MTP are with the file of 4 December 2026.

| engine | model file | server starts at 1, 8, 16, 32 and 64 requests |
|---|---|---|
| konyok, MTP (default) | 7 December 2026 | 2, 2, 2, 2 and 2 |
| konyok, no MTP | 4 December 2026 | 2, 2, 2, 2 and 2 |
| llama.cpp 1.2.0, MTP | 7 December 2026 | 1, 1, 2, 2 and 1 |
| llama.cpp 1.2.0, no MTP (default) | 4 December 2026 | 3, 3, 3, 3 and 3 |
| llama.cpp 1.2.0, MTP, `--cache-ram 0` | 7 December 2026 | 2 at 64 |

Where there is more than one start, the number is the median. For llama.cpp with MTP we left out one start at 1 and 8 requests, because another program was busy on the Mac.

| part of the file | sha256 |
|---|---|
| first, 7 December 2026 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| first, 4 December 2026 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| second, both versions | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
<!-- /bench:settings -->

On 28 December 2026 the publisher replaced the file again, this time with newly made weights. If you download the model today, you get
that one. All our figures are from the older files. The one of 7 December is `UD-Q4_K_XL` at revision `3260a77d6f04`.

The requests go over HTTP, all at the same moment, with short chat prompts of about 70 tokens. MTP means drafts from the
model's own MTP head. konyok has them on by default, llama.cpp has them off.

<!-- bench:many -->
<table>
<tr><th rowspan="2">requests<br>at once</th>
<th colspan="2">konyok<br>MTP (default)</th>
<th colspan="2">konyok<br>no MTP</th>
<th colspan="2">llama.cpp 1.2.0<br>MTP</th>
<th colspan="2">llama.cpp 1.2.0<br>no MTP (default)</th>
</tr>
<tr><th>total</th><th>decode only</th><th>total</th><th>decode only</th><th>total</th><th>decode only</th><th>total</th><th>decode only</th></tr>
<tr><td>1</td><td align="right"><b>172</b></td><td align="right"><b>180</b></td><td align="right">131</td><td align="right">135</td><td align="right">118</td><td align="right">125</td><td align="right">93</td><td align="right">97</td></tr>
<tr><td>8</td><td align="right">422</td><td align="right">466</td><td align="right"><b>433</b></td><td align="right"><b>476</b></td><td align="right">359</td><td align="right">429</td><td align="right">369</td><td align="right">396</td></tr>
<tr><td>16</td><td align="right"><b>583</b></td><td align="right"><b>691</b></td><td align="right">497</td><td align="right">557</td><td align="right">260</td><td align="right">288</td><td align="right">482</td><td align="right">523</td></tr>
<tr><td>32¹</td><td align="right"><b>840</b></td><td align="right"><b>1,121</b></td><td align="right">694</td><td align="right">840</td><td align="right">386</td><td align="right">445</td><td align="right">313</td><td align="right">328</td></tr>
<tr><td>64¹</td><td align="right"><b>1,036</b></td><td align="right"><b>1,535</b></td><td align="right">953</td><td align="right">1,313</td><td align="right">478</td><td align="right">619</td><td align="right">455</td><td align="right">501</td></tr>
</table>

Total: all answer tokens divided by the whole time, prompt time included. Decode only: answer tokens per second while all requests are generating at once. The clock starts when the last request gets its first token and stops when the first request is finished. Prompt time is left out. Both engines are measured the same way.

Warm-up: both engines run every number of requests twice in a row, with other prompts. For konyok the second run counts. For llama.cpp the faster of the two counts, because saving old answers to its prompt cache can slow the second one down.

¹ See [Accuracy](#accuracy).

At 64 requests we are 2.10 times as fast in total. There llama.cpp also has its best total over all request counts, 492. Its best in decode only is 624, against our 1,535. Both came from the run with `--cache-ram 0`, which is not in the table.
<!-- /bench:many -->

With one request konyok makes about 137 drafts per answer, and about 79 % of them are right. At 8 requests it hardly drafts
and is about 3 % slower than without MTP.

By default konyok gives this model at most 8 slots. For more requests at once you have to set `slots`.

Time to the first token, in seconds:

<!-- bench:first-token -->
<table>
<tr><th rowspan="2">requests<br>at once</th>
<th colspan="1">konyok<br>MTP (default)</th>
<th colspan="1">konyok<br>no MTP</th>
<th colspan="1">llama.cpp 1.2.0<br>MTP</th>
<th colspan="1">llama.cpp 1.2.0<br>no MTP (default)</th>
</tr>
<tr><th>seconds</th><th>seconds</th><th>seconds</th><th>seconds</th></tr>
<tr><td>1</td><td align="right">0.07</td><td align="right"><b>0.06</b></td><td align="right">0.13</td><td align="right">0.12</td></tr>
<tr><td>8</td><td align="right">0.30</td><td align="right"><b>0.27</b></td><td align="right">0.81</td><td align="right">0.42</td></tr>
<tr><td>16</td><td align="right">0.61</td><td align="right"><b>0.56</b></td><td align="right">1.33</td><td align="right">0.72</td></tr>
<tr><td>32¹</td><td align="right">1.22</td><td align="right"><b>1.15</b></td><td align="right">1.77</td><td align="right">1.39</td></tr>
<tr><td>64¹</td><td align="right">2.79</td><td align="right"><b>2.66</b></td><td align="right">4.21</td><td align="right">3.19</td></tr>
</table>
<!-- /bench:first-token -->

### The first run

The tables above leave out the first run of konyok, so here it is. These are both runs with 64 requests, in total tokens
per second. The first one is also the first work the server does after its start. With `--cache-ram 0` llama.cpp does not
save old answers.

<!-- bench:runs -->
| engine | first run | second run |
|---|---:|---:|
| konyok, MTP (default) | 814 | 1,036 |
| konyok, no MTP | 798 | 953 |
| llama.cpp 1.2.0, MTP | 478 | 393 |
| llama.cpp 1.2.0, no MTP (default) | 455 | 398 |
| llama.cpp 1.2.0, MTP, `--cache-ram 0` | 485 | 492 |
<!-- /bench:runs -->

And this is a fresh server whose very first work is 32 requests at once, one start per engine.

<!-- bench:cold -->
| engine | model file | total, tokens per second | first token |
|---|---|---:|---:|
| konyok | 7 December 2026 | 581 | 2.47 s |
| llama.cpp 1.2.0 | 4 December 2026 | 305 | 1.83 s |
<!-- /bench:cold -->

## Where we are not ahead

<!-- bench:behind -->
- On a [fresh server](#the-first-run) llama.cpp gives the first token sooner.
- MTP does not make us faster at 8 requests.
- We use [more memory](#memory).
- Small dense models are [slower](#other-models).
- [Vulkan](#vulkan) is slower, and CUDA fails to load most of the models we tried.
<!-- /bench:behind -->

## Memory

We use more memory than llama.cpp. These are peaks from one run each. They count the process with its GPU buffers and the
pages of the model file that are in memory. Longer answers need more. konyok ran with MTP and llama.cpp without, as both do by
default. We need about 20 % more with 8 slots and about 16 % more with 32. Both used the model file of
4 December 2026. konyok was a build from earlier on 27 December, before our last change to attention.

<!-- bench:memory -->
| slots | konyok, peak | llama.cpp 1.2.0, peak |
|---|---:|---:|
| 8 | 33.0 GB | 27.4 GB |
| 32 | 40.9 GB | 35.3 GB |
<!-- /bench:memory -->

## Long prompts

This is one chat that grows from 4,096 to 131,072 tokens on konyok 0.1.1, konyok 0.1.0 and llama.cpp 1.2.0. Each time we add new
text and let the model write 128 tokens. "Reading" is the speed for the new text. "Writing" is the speed after that, prompt time not
included. All figures are tokens per second from 30 December 2026, measured before the release at commit dc58e0ca9 of our development
tree. They are medians of 1 to 3 server starts, and the model file was already in memory.

With "matrix units off" we switch off the matrix units of the M5 Ultra in both engines. Our kernels then take the same path as on M1
to M4. It is still a much faster Mac, so only the comparison between the columns can carry over, not the numbers.

<!-- bench:long -->
**Qwen4-35B-A3B, matrix units**

| tokens in the chat | reading, 0.1.0 | reading, 0.1.1 | reading, llama.cpp | writing, 0.1.0 | writing, 0.1.1 | writing, llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | **4,755** | 4,722 | 3,623 | 191 | **205** | 156 |
| 16,384 | **6,111** | 6,013 | 3,655 | 224 | **255** | 188 |
| 32,768 | **4,758** | 4,743 | 3,531 | 192 | **239** | 183 |
| 65,536 | 4,549 | **4,573** | 3,514 | 147 | **204** | 159 |
| 131,072 | **3,662** | 3,654 | 3,192 | 126 | **218** | 154 |

**Qwen4-35B-A3B, matrix units off**

| tokens in the chat | reading, 0.1.0 | reading, 0.1.1 | reading, llama.cpp | writing, 0.1.0 | writing, 0.1.1 | writing, llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | **2,676** | 2,570 | 2,577 | 177 | **193** | 157 |
| 16,384 | **3,026** | **3,026** | 2,513 | 223 | **254** | 191 |
| 32,768 | **2,848** | 2,845 | 2,471 | 195 | **240** | 196 |
| 65,536 | **2,780** | 2,768 | 2,463 | 142 | **210** | 162 |
| 131,072 | **2,501** | **2,501** | 2,299 | 129 | **222** | 153 |

**Qwen3.6-35B-A3B, matrix units**

| tokens in the chat | reading, 0.1.0 | reading, 0.1.1 | reading, llama.cpp | writing, 0.1.0 | writing, 0.1.1 | writing, llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 5,420 | **8,354** | 5,659 | 147 | **187** | 132 |
| 16,384 | 4,748 | **6,954** | 5,189 | 134 | **152** | 129 |
| 32,768 | 3,741 | **5,036** | 4,092 | 113 | **136** | 119 |
| 65,536 | 3,304 | **4,045** | 3,645 | 85 | **110** | 98 |
| 131,072 | 1,674 | 1,765 | **1,845** | 60 | **85** | 80 |

**Qwen3.6-35B-A3B, matrix units off**

| tokens in the chat | reading, 0.1.0 | reading, 0.1.1 | reading, llama.cpp | writing, 0.1.0 | writing, 0.1.1 | writing, llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 2,028 | 2,692 | **3,594** | 145 | **187** | 135 |
| 16,384 | 1,973 | **3,006** | 2,981 | 131 | **147** | 129 |
| 32,768 | 1,589 | 2,234 | **2,264** | 111 | **134** | 118 |
| 65,536 | 1,413 | 1,917 | **1,940** | 85 | **104** | 100 |
| 131,072 | 766 | **938** | 899 | 60 | **81** | 79 |
<!-- /bench:long -->

- **Drafts:** with Qwen4 both engines drafted up to 3 tokens per step from the MTP head and had one slot. By default konyok now drafts up to
  2. With Qwen3.6 konyok drafts from repeated text, as it does by default, and llama.cpp does not draft.
- **llama.cpp settings:** `-np 1 -fa on -b 4096 -ub 4096`, for Qwen4 also `--spec-type draft-mtp --spec-draft-n-max 3`.
- **Qwen4 file:** the first part is the one of 7 December 2026.

Without drafts in either engine, matrix units on, one server start each, writing in tokens per second:

| tokens in the chat | Qwen4-35B-A3B, 0.1.1 | Qwen4-35B-A3B, llama.cpp |
|---:|---:|---:|
| 4,096 | **134** | 95 |
| 16,384 | **134** | 93 |
| 32,768 | **132** | 90 |
| 65,536 | **123** | 84 |
| 131,072 | **117** | 74 |

llama.cpp reads the longest prompt slightly faster in this run, 3,577 against 3,476.

We left out some starts, for 0.1.0 and 0.1.1. When the model file was not in memory yet, Qwen4 read about a third slower. We repaired that
after these runs, just before the release. And in the first two starts of the new build Qwen3.6 read the first 4,096 tokens at less than half of the speed in the table. Later
starts did not show that. We think macOS builds our GPU programs at that point, but we have not proven it.

## A new prompt while others wait

While we read a new prompt, everyone else slows down, and with us more than with llama.cpp. We sent a prompt of 1,200 tokens
while 24 other requests were being answered. The others kept 26 % of their speed, with llama.cpp 47 %. The new request got
its first token after 0.25 s, with llama.cpp after 0.77 s. That was one server start on 27 December 2026, konyok
3897b7c71, without MTP. Since 0.1.1 a long prompt leaves the others about half of the time. We have not repeated this test yet.

## Other models

One request at a time, konyok and llama.cpp 0.9.0 on the same file, 2 December 2026. `pp512` is reading a prompt of 512
tokens, `tg128` is writing 128 tokens. Both are in tokens per second. These were development builds, and we want to repeat them.

| model | engine | pp512 | tg128 |
|---|---|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_XL | llama.cpp | 4903.7 | 133.8 |
| | konyok | 4987.8 | 150.3 |
| Qwen3-4B Q8_0 | llama.cpp | 7067 | 144.9 |
| | konyok | 6667 | 130.7 |

The Qwen3.6 rows are means of three runs. On the small dense Qwen3-4B we are 6 % slower at reading and 10 % slower at writing.

```sh
llama-bench -m $MODEL -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 2048 -ub 512 -p 512 -n 128 -r 3
konyok bench --model $MODEL --device metal:0 -p 512 -n 128 -r 3 --ubatch 512
```

## Vulkan

Qwen3.6-35B-A3B UD-Q4_K_XL on an AMD Strix Halo (Radeon 8060S, RADV), one request, 4 December 2026, llama.cpp b12464. Tokens per
second:

| | llama.cpp | konyok |
|---|---:|---:|
| writing, empty context | 58.6 | 56.2 |
| writing after 31k tokens | 49.4 | 45.5 |
| reading a prompt of 31k tokens | 1123 | 986 |

A quick check on 25 December had us at about half of llama.cpp's speed on a prompt of that length. We do not know why yet.

## Accuracy

With many requests at once, konyok rounds some of its arithmetic to go faster. This fast mode is the default. It starts when
one decode step holds 24 rows, and from 40 rows on it also rounds the weights of the experts. A request is one row and a draft
is another, so with MTP half as many requests are enough. It only happens on Macs with matrix units (M5), and it makes the
text of an answer depend on what else is running.

**From 40 rows on we miss our own target.** That is 20 requests with MTP, or 40 without. The target says that we may not be
further from the exact result than llama.cpp in any of four checks. We ran 32 short stored prompts with 256 tokens each, which
makes 8,192 positions:

| engine | rows in a step | mean KL | largest KL | other best token | KL above 0.1 |
|---|---:|---:|---:|---:|---:|
| konyok | 32 | 0.0025 | 1.08 | 78 | 21 |
| konyok | 64 | 0.0035 | **2.34** | 86 | 32 |
| llama.cpp 0.9.0, first run | 32 | 0.0061 | 1.94 | 135 | 72 |
| llama.cpp 0.9.0, second run | 32 | 0.0059 | 1.52 | 133 | 78 |

The check we miss is the largest KL divergence, 2.34 against 1.94 and 1.52. The other three are better than llama.cpp's. On 384
more prompts with 98,304 positions all four were better. The rounded expert weights cause the miss.

This was konyok 3897b7c71 with a measurement patch on 27 December 2026, before our last change to attention, and
llama.cpp a day earlier. It says nothing about long prompts. The comparison is with llama.cpp 0.9.0; we have not repeated it with the version in the speed tables.

### Reading a prompt

This is another test, with one text at a time. We compared both engines with the same file computed in full precision, at 554
positions of six fixed texts. Lower KL is better, and more of the same best token is better.

| engine | tokens per step | mean KL | largest KL | same best token |
|---|---:|---:|---:|---:|
| konyok | 4,096 | 0.0122 | 0.61 | 96.39 % |
| llama.cpp 1.2.0 | 512 | 0.0133 | 0.84 | 97.11 % |

The two are too close to call. Both ran with their default step size. konyok was a build from earlier on
27 December, before our last change to attention. We have not repeated this test since.

### How to avoid it

Leave the slots alone. No model gets more than 8 by default, and that is too few to get there, even with MTP. If you need
more, stay below 20 slots with MTP or below 40 without.

Or use the exact mode. Send `"fast": false` in a request, set `fast = false` in `[model.options.extra]` for one model, or set
`numerics = "exact"` in `[engine]` for the whole server. A request then gets the same bits alone and in a crowd. That is not
true yet for Bonsai on Metal, and for any model on CUDA or the CPU, when more than 8 requests run at once.
On the CPU and on the general executor a request alone also needs [another setting](limits.md#speed-memory-and-accuracy).

Exact does not mean full precision. On Metal, prompts are computed in lower precision in both modes, except where the weights
are F16 or BF16. For 2-bit weights (Q2_0, PQ2_0) `--prefill-gemm exact` makes prompts more precise.

## Kernel benchmarks

These use criterion and build offline. GPU time comes from device timestamps. If you point them at a llama.cpp checkout, they
also run llama.cpp's own Metal kernels on the same buffers.

```sh
cargo bench -p konyok-quant --features konyok-backend/metal
cargo bench -p konyok-attn --features konyok-backend/metal
KONYOK_GGML_SRC=~/src/llama.cpp cargo bench -p konyok-quant --features konyok-backend/metal
```

You get a table with time, throughput, speed next to ggml and the largest error. A JSON copy lands in
`target/konyok-bench/<bench>.json`. Baselines for one machine are in `crates/konyok-bench/baselines/`.

## Where the numbers come from

The chart in the README and the tables on many requests and memory are written by
[`assets/bench/render.py`](../assets/bench/render.py) from [one data file](../assets/bench/qwen4-m5-ultra.json). The
konyok commits named in that file are from our internal repository, so you will not find them here.
