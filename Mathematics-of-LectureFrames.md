# Mathematics of LectureFrames

This page explains **every equation the LectureFrames code runs**, from the moment a video is sampled to the moment a PDF page is drawn.

For each idea the page gives, in this order:

1. **The concept.** What the mathematical tool is in general, before it has anything to do with lectures.
2. **The exact formula.**
3. **Why it works.** A short derivation or argument.
4. **Proof it is in the code.** The exact source line, with each symbol in the formula matched to a variable in the code.
5. **A worked example** with real numbers, most of them checked by running OpenCV.

> **Code version.** Line links point to commit [`4104eb3`](https://github.com/ThePlator/LectureFrames/commit/4104eb3), which includes the bug fixes from [#16](https://github.com/ThePlator/LectureFrames/pull/16). Behaviour that changed in that commit is marked.
>
> **Scope.** This page documents what the code *does today*. Ideas that are planned but not built are listed at the end, with links to their issues, and are kept separate so nothing here is overstated.

---

## Contents

- [Notation](#notation)
- [The pipeline at a glance](#the-pipeline-at-a-glance)
- **Part A · Foundations used everywhere**
  - [A1 · An image is a function on a grid](#a1--an-image-is-a-function-on-a-grid)
  - [A2 · Greyscale conversion](#a2--greyscale-conversion)
  - [A3 · Discrete convolution](#a3--discrete-convolution)
  - [A4 · Mean and variance](#a4--mean-and-variance)
  - [A5 · Indicator functions, unions and inclusion–exclusion](#a5--indicator-functions-unions-and-inclusionexclusion)
  - [A6 · Distances: the L1 norm and Hamming distance](#a6--distances-the-l1-norm-and-hamming-distance)
  - [A7 · argmin, argmax and lexicographic order](#a7--argmin-argmax-and-lexicographic-order)
- **Part B · The pipeline, stage by stage**
  - [§1 · Sampling the video in time](#1--sampling-the-video-in-time)
  - [§2 · Person detection with YOLOv8n](#2--person-detection-with-yolov8n)
  - [§3 · Person coverage P(t)](#3--person-coverage-pt)
  - [§4 · Sharpness S(t): variance of the Laplacian](#4--sharpness-st-variance-of-the-laplacian)
  - [§5 · The clean predicate](#5--the-clean-predicate)
  - [§6 · Change detection: mean absolute difference](#6--change-detection-mean-absolute-difference)
  - [§7 · Change detection: SSIM](#7--change-detection-ssim)
  - [§8 · Splitting the video into segments](#8--splitting-the-video-into-segments)
  - [§9 · Choosing one frame per segment](#9--choosing-one-frame-per-segment)
  - [§10 · Merging duplicate picks with a perceptual hash](#10--merging-duplicate-picks-with-a-perceptual-hash)
  - [§11 · Output: PDF geometry and timestamps](#11--output-pdf-geometry-and-timestamps)
  - [§12 · Input guards](#12--input-guards)
- [Parameter reference](#parameter-reference)
- [Mathematics that is *not* used](#mathematics-that-is-not-used)
- [Planned mathematics (roadmap)](#planned-mathematics-roadmap)
- [References](#references)

---

## Notation

| Symbol | Meaning |
|---|---|
| $I(x, y)$ | A colour frame. $W \times H$ pixels, 3 channels, values 0–255. |
| $I_g(x, y)$ | The greyscale version of a frame. |
| $\Omega$ | The set of all pixel positions in a frame. Its size is $\lvert\Omega\rvert = WH$. |
| $t_i$ | The time, in seconds, of the $i$-th sampled frame. |
| $\Delta t$ | Sampling interval in seconds. Default 3.0. |
| $M_p(x, y)$ | Person mask: 1 where a detected person's box covers the pixel, 0 elsewhere. |
| $P(t)$ | Person coverage: percentage of the frame inside person boxes. |
| $S(t)$ | Sharpness: variance of the Laplacian. |
| $\Delta(t_i)$ | Change score between frame $t_i$ and frame $t_{i-1}$, between 0 and 1. |
| $S_k$ | The $k$-th segment: a run of consecutive frames showing the same content. |
| $\tau_p, \tau_b, \tau_c$ | Thresholds: person 8.0 %, blur 50.0, change 0.15. |

---

## The pipeline at a glance

```mermaid
flowchart LR
    A[YouTube URL] --> B["Download ≤720p<br/>(§12)"]
    B --> C["Sample every Δt<br/>(§1)"]
    C --> D["YOLOv8n boxes<br/>(§2)"]
    D --> E["Coverage P(t)<br/>(§3)"]
    C --> F["Sharpness S(t)<br/>(§4)"]
    E --> G["clean(t)<br/>(§5)"]
    F --> G
    C --> H["Δ(t) MAD or SSIM<br/>(§6, §7)"]
    H --> I["Segments S_k<br/>(§8)"]
    G --> J["Pick t*_k<br/>(§9)"]
    I --> J
    J --> K["Merge duplicates<br/>(§10)"]
    K --> L["PDF + ZIP<br/>(§11)"]
```

The whole decision reduces to one rule, applied to every segment:

```math
t_k^{*} =
\begin{cases}
\max \{\, t \in S_k : \mathrm{clean}(t) \,\} & \text{if at least one frame in } S_k \text{ is clean} \\[6pt]
\underset{t \in S_k}{\arg\min}\ \big(\, \lnot\,\mathrm{sharp}(t),\ P(t),\ -S(t) \,\big) & \text{otherwise (PARTIAL)}
\end{cases}
```

The rest of this page builds every piece of that rule from first principles.

---

# Part A · Foundations used everywhere

## A1 · An image is a function on a grid

**Concept.** A digital image is a function that gives a number (or three numbers for colour) at each point of a finite grid:

```math
I : \{0, \dots, W-1\} \times \{0, \dots, H-1\} \to \{0, 1, \dots, 255\}^3
```

Every operation on this page (blurring, differencing, measuring sharpness) is arithmetic on that function. Integrals from continuous maths become sums over the grid, and derivatives become differences between neighbouring pixels.

**In the code.** OpenCV loads frames as NumPy arrays of shape `(H, W, 3)` with `dtype=uint8`. The value `img[y, x]` is $I(x, y)$. Note the order: row (y) first, then column (x).

---

## A2 · Greyscale conversion

**Concept.** Human eyes are most sensitive to green and least to blue. A greyscale value that matches perceived brightness (luma) is a weighted sum of the three channels, with weights from ITU-R BT.601:

```math
I_g(x, y) = 0.299\,R(x, y) + 0.587\,G(x, y) + 0.114\,B(x, y)
```

The weights add up to 1, so white (255, 255, 255) stays 255 and black stays 0.

**Proof it is in the code.** `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` in [`quality.py` L74–L77](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/quality.py#L74-L77), and `cv2.imread(path, cv2.IMREAD_GRAYSCALE)` in [`selector.py` L135–L136](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L135-L136). Both use the BT.601 weights. OpenCV stores channels in **B, G, R** order, which the conversion code accounts for.

**Worked example (run in OpenCV).** Pure red (R = 255, G = 0, B = 0): $0.299 \times 255 = 76.2 \to 76$. OpenCV returns **76**.

---

## A3 · Discrete convolution

**Concept.** Convolution slides a small grid of weights, the **kernel** $K$, over the image. At each pixel it multiplies the kernel by the pixels underneath and adds them up:

```math
(K * I)(x, y) = \sum_{i=-r}^{r} \sum_{j=-r}^{r} K(i, j)\; I(x - i,\ y - j)
```

With different kernels, the same operation blurs, sharpens or detects edges. For a symmetric kernel, like every kernel used in LectureFrames, flipping the kernel changes nothing, so convolution and correlation give the same result.

**Borders.** At the image edge some neighbours don't exist. OpenCV's default, `BORDER_REFLECT_101`, mirrors the image without repeating the edge pixel: the row `… c b a | b c …` has `a` as the edge.

**Where it is used.** The Laplacian (§4) and the Gaussian blur in SSIM (§7).

---

## A4 · Mean and variance

**Concept.** For a list of $n$ numbers $v_1, \dots, v_n$:

```math
\mu = \frac{1}{n}\sum_{i=1}^{n} v_i,
\qquad
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n} (v_i - \mu)^2
```

The mean $\mu$ is the average. The variance $\sigma^2$ is the average squared distance from the mean: it is large when the values are spread out and 0 when they are all equal.

**A useful identity.** Expanding the square gives

```math
\sigma^2 = \frac{1}{n}\sum v_i^2 - 2\mu \cdot \frac{1}{n}\sum v_i + \mu^2 = \overline{v^2} - \mu^2
```

that is, **variance = mean of the squares − square of the mean**. SSIM (§7) uses this identity to compute local variances quickly.

**Population vs sample.** The code divides by $n$, not $n - 1$. NumPy's `.var()` does this by default (`ddof=0`). For a frame with about a million pixels the difference is negligible.

**Proof it is in the code.** `laplacian.var()` in [`quality.py` L80](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/quality.py#L80), and the `E[X²] − E[X]²` form in [`selector.py` L183–L185](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L183-L185).

---

## A5 · Indicator functions, unions and inclusion–exclusion

**Concept.** The indicator function of a set $A$ is 1 inside $A$ and 0 outside:

```math
\mathbf{1}_A(x) = \begin{cases} 1 & x \in A \\ 0 & x \notin A \end{cases}
\qquad\Longrightarrow\qquad
\lvert A \rvert = \sum_{x} \mathbf{1}_A(x)
```

Summing an indicator counts the elements of the set, which for pixels means measuring an area.

**Inclusion–exclusion.** The size of a union is *not* the sum of the sizes when the sets overlap, because the overlap would be counted twice:

```math
\lvert A \cup B \rvert = \lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert
```

For $n$ sets the formula has $2^n - 1$ terms, alternating in sign:

```math
\Big\lvert \bigcup_{j=1}^{n} B_j \Big\rvert = \sum_{j} \lvert B_j \rvert - \sum_{j \lt l} \lvert B_j \cap B_l \rvert + \sum_{j \lt l \lt m} \lvert B_j \cap B_l \cap B_m \rvert - \cdots
```

**The shortcut LectureFrames uses.** Instead of evaluating that sum, paint every set into one binary grid and count the ones. A pixel inside several boxes is set to 1 several times but is still counted once:

```math
\mathbf{1}_{\cup_j B_j}(x) = \max_j \mathbf{1}_{B_j}(x)
\qquad\Longrightarrow\qquad
\Big\lvert \bigcup_j B_j \Big\rvert = \sum_x \max_j \mathbf{1}_{B_j}(x)
```

This gives the exact inclusion–exclusion answer in $O(WH)$ time for any number of boxes. Used in §3.

---

## A6 · Distances: the L1 norm and Hamming distance

**Concept.** A distance (metric) $d$ measures how different two objects are. It satisfies $d(a, a) = 0$, $d(a, b) = d(b, a)$, and the triangle inequality $d(a, c) \le d(a, b) + d(b, c)$.

**L1 distance** (Manhattan distance) between two images treated as long vectors:

```math
d_1(a, b) = \sum_{x} \lvert a(x) - b(x) \rvert
```

Dividing by the number of pixels and by 255 gives the **mean absolute difference** (MAD), which always lies between 0 and 1. Used in §6.

**Hamming distance** between two bit strings of equal length is the number of positions where they differ:

```math
d_H(h_a, h_b) = \sum_{i=1}^{64} \big( h_{a,i} \oplus h_{b,i} \big)
```

where $\oplus$ is XOR (1 when the bits differ). Used in §10.

---

## A7 · argmin, argmax and lexicographic order

**Concept.** $\min$ returns the smallest **value**. $\arg\min$ returns **which item** gives it:

```math
\underset{t \in T}{\arg\min}\ f(t) = \text{the } t \in T \text{ for which } f(t) \text{ is smallest}
```

**Lexicographic order** compares tuples the way a dictionary compares words: compare the first entries; only if they are equal, compare the second; and so on.

```math
(a_1, a_2, a_3) \lt_{\text{lex}} (b_1, b_2, b_3) \iff a_1 \lt b_1 \ \lor\ (a_1 = b_1 \land a_2 \lt b_2) \ \lor\ (a_1 = b_1 \land a_2 = b_2 \land a_3 \lt b_3)
```

**Proof it is in the code.** Python compares tuples lexicographically, and `False < True`. So `min(items, key=lambda f: (a, b, c))` is exactly $\arg\min$ under lexicographic order. Used in §9 and §10.

---

# Part B · The pipeline, stage by stage

## §1 · Sampling the video in time

**Concept.** A video is a sequence of still frames at a frame rate $f$ (frames per second). Analysing all of them is too slow, so LectureFrames takes a **uniform sample**: an arithmetic sequence of times with common difference $\Delta t$.

**Exact formulas.** With $F$ total frames, the duration is $T = F / f$. The sample times and their frame numbers are:

```math
t_i = i \cdot \Delta t, \qquad i = 0, 1, 2, \dots \quad \text{while } t_i \lt T
```

```math
n_i = \mathrm{round}(t_i \cdot f), \qquad \text{stop if } n_i \ge F
```

**How many samples?** The loop keeps $t_i$ while $i \cdot \Delta t \lt T$, i.e. $i \lt T/\Delta t$. The number of non-negative integers below $T/\Delta t$ is

```math
N = \left\lceil \frac{T}{\Delta t} \right\rceil
```

**Proof it is in the code.** [`extractor.py` L103–L133](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/extractor.py#L103-L133):

| Formula | Code |
|---|---|
| $T = F / f$ | `duration = total_frames / fps` |
| $t_{i+1} = t_i + \Delta t$ while $t_i \lt T$ | `while curr_time < duration: … curr_time += interval_seconds` |
| $n_i = \mathrm{round}(t_i f)$ | `frame_number = int(round(ts * fps))` |
| stop if $n_i \ge F$ | `if total_frames > 0 and frame_number >= total_frames: break` |

If OpenCV reports a frame rate of 0 or NaN, $f = 30$ is used. The check `fps != fps` is a standard NaN test, because NaN is the only value not equal to itself.

**Worked example: the README benchmarks.**

| Video | $T$ | $\Delta t$ | $T / \Delta t$ | $N = \lceil T/\Delta t \rceil$ | Reported |
|---|---|---|---|---|---|
| Slide lecture | 207 s | 4.0 s | 51.75 | **52** | 52 |
| Whiteboard lecture | 45 s | 3.0 s | 15.00 | **15** | 15 |
| Screen tutorial | 223 s | 5.0 s | 44.60 | **45** | 45 |

**Consequence.** Something on screen for less than $\Delta t$ is not guaranteed a sample. If it starts at a random moment and lasts $w$ seconds, a sample lands inside it with probability $\min(1, w/\Delta t)$, because the sample grid repeats every $\Delta t$ and the event covers a fraction $w/\Delta t$ of each period.

**Timestamps in file names.** $t_i$ is turned into `HH-MM-SS` with integer division and remainders ([`extractor.py` L44–L57](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/extractor.py#L44-L57)), with $s = \mathrm{round}(t)$:

```math
h = \left\lfloor \frac{s}{3600} \right\rfloor, \quad
m = \left\lfloor \frac{s \bmod 3600}{60} \right\rfloor, \quad
\text{sec} = s \bmod 60
```

Example: $t = 3725.4 \to s = 3725 \to h = 1,\ m = \lfloor 125/60 \rfloor = 2,\ \text{sec} = 5 \to$ `01-02-05`.

---

## §2 · Person detection with YOLOv8n

**Concept.** YOLOv8n ("You Only Look Once", nano size) is a convolutional neural network: a very large function $g_\theta$ with fixed learned weights $\theta$, about 3.2 million of them. It takes an image and outputs candidate boxes, each with a class and a confidence:

```math
g_\theta(I) = \big\{ (x_1, y_1, x_2, y_2,\ c,\ \text{class}) \big\}
```

**What happens inside the Ultralytics library during `model.predict`:**

1. **Letterbox resize.** The frame is scaled so its longer side is 640 px, keeping the aspect ratio, and padded to a multiple of 32.
2. **Forward pass** through the network, producing thousands of candidate boxes.
3. **Confidence filter.** Keep candidates with $c \ge 0.25$ and class "person" (class 0 in the COCO dataset).
4. **Non-maximum suppression (NMS).** The same person often gets several overlapping boxes. NMS keeps the highest-confidence box and deletes any box that overlaps it too much, measured by **intersection over union**:

```math
\mathrm{IoU}(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} \in [0, 1]
```

   A box is removed when its IoU with a kept box is above 0.7, the Ultralytics default.

5. **Map back.** Boxes are scaled back to the original frame size.

**Proof it is in the code.** [`person_filter.py` L218–L224](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/person_filter.py#L218-L224):

```python
results = model.predict(source=image_paths, classes=[0], conf=self.conf_threshold, verbose=False, batch=len(image_paths))
```

`classes=[0]` is "person only", and `conf=self.conf_threshold` is $c \ge 0.25$. Frames go through in batches of 16. The returned `result.boxes.xyxy` are the $(x_1, y_1, x_2, y_2)$ corners in original-frame pixels.

**About gradient descent.** The weights $\theta$ were learned by Ultralytics on the COCO dataset using **stochastic gradient descent**: repeatedly nudging the weights against the gradient of a loss function $\mathcal{L}$ that measures how wrong the predicted boxes are,

```math
\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}(\theta)
```

where $\eta$ is the learning rate. **LectureFrames never runs gradient descent.** It downloads the finished weights (`yolov8n.pt`) and only evaluates $g_\theta$. No training happens in this project.

---

## §3 · Person coverage P(t)

**Concept.** Turn YOLO's boxes into one number: the percentage of the frame that lies inside **any** person box. This is the area of a union of rectangles divided by the frame area (see [A5](#a5--indicator-functions-unions-and-inclusionexclusion)).

**Exact formulas.** Each box is first clamped to the frame, so boxes that stick out past the edge don't count area outside the picture:

```math
x_1 \leftarrow \min(W, \max(0, x_1)), \quad x_2 \leftarrow \min(W, \max(0, x_2)), \quad \text{same for } y \text{ with } H
```

Then:

```math
M_p(x, y) = \max_j \mathbf{1}_{B_j}(x, y),
\qquad
P(t) = 100 \cdot \frac{\sum_{(x,y) \in \Omega} M_p(x, y)}{W H}
```

and the frame passes the person test when

```math
\text{person-clean}(t) \iff P(t) \le \tau_p = 8.0
```

**Proof it is in the code.** [`person_filter.py` L56–L88](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/person_filter.py#L56-L88):

| Formula | Code |
|---|---|
| $M_p = 0$ everywhere to start | `mask = np.zeros((height, width), dtype=np.uint8)` |
| clamp each corner | `x1 = max(0, min(width, x1))`, same for the others |
| $M_p \leftarrow \max(M_p, \mathbf{1}_{B_j})$ | `mask[y1:y2, x1:x2] = 1` (setting 1 twice is still 1) |
| $\sum M_p$ | `np.count_nonzero(mask)` |
| $P = 100 \cdot \sum M_p / (WH)$ | `(occluded_pixels / total_pixels) * 100.0` |
| reject when $P \gt \tau_p$ | `if coverage_pct > self.area_threshold:` ([L234](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/person_filter.py#L234)) |

Since [#16](https://github.com/ThePlator/LectureFrames/pull/16), $P(t)$ is stored for **every** frame in `PersonFilterResult.coverage`, and `build_frame_metadata` applies $P \le \tau_p$ ([`selector.py` L105](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L105)). Before that fix, frames that passed were stored as 0 % ([#1](https://github.com/ThePlator/LectureFrames/issues/1)).

**Worked example (1280 × 720 frame, 921,600 px).**

- Box A: (100, 100) to (400, 700), area $300 \times 600 = 180{,}000$.
- Box B: (300, 200) to (500, 700), area $200 \times 500 = 100{,}000$.
- Overlap: x from 300 to 400, y from 200 to 700, area $100 \times 500 = 50{,}000$.

```math
\lvert A \cup B \rvert = 180{,}000 + 100{,}000 - 50{,}000 = 230{,}000
\qquad
P = 100 \cdot \frac{230{,}000}{921{,}600} = 24.96\,\%
```

Simply adding the boxes would give 30.38 %, overstating coverage by the double-counted overlap.

**Limitation.** $M_p$ is a rectangle, so it includes the empty space around arms and legs. $P$ also ignores *what* is behind the person. Both are addressed in [#5](https://github.com/ThePlator/LectureFrames/issues/5).

---

## §4 · Sharpness S(t): variance of the Laplacian

This is the most mathematical stage, so it gets the fullest treatment.

### 4.1 Concept: the Laplacian is a second derivative

For a smooth function of two variables, the **Laplacian** is the sum of the second partial derivatives:

```math
\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}
```

A second derivative measures **curvature**: how quickly the slope changes. In a flat region of an image (blank board) it is 0. In a smooth gradient (soft shadow) it is small. At a crisp edge (pen stroke, text) the slope changes suddenly, so the Laplacian is large.

### 4.2 Deriving the 3×3 kernel from Taylor series

We need a version of $\partial^2 I / \partial x^2$ that only uses neighbouring pixels. Expand $I$ by Taylor's theorem a step $h$ to the right and a step $h$ to the left:

```math
I(x+h) = I(x) + h\,I'(x) + \tfrac{h^2}{2} I''(x) + \tfrac{h^3}{6} I'''(x) + O(h^4)
```

```math
I(x-h) = I(x) - h\,I'(x) + \tfrac{h^2}{2} I''(x) - \tfrac{h^3}{6} I'''(x) + O(h^4)
```

Add them. The odd-order terms cancel:

```math
I(x+h) + I(x-h) = 2I(x) + h^2 I''(x) + O(h^4)
\quad\Longrightarrow\quad
I''(x) = \frac{I(x+h) - 2I(x) + I(x-h)}{h^2} + O(h^2)
```

Pixels are one unit apart, so $h = 1$:

```math
\frac{\partial^2 I}{\partial x^2} \approx I(x+1) - 2I(x) + I(x-1)
```

The same holds in $y$. Adding the two directions gives the **5-point stencil**:

```math
\nabla^2 I(x, y) \approx I(x{+}1, y) + I(x{-}1, y) + I(x, y{+}1) + I(x, y{-}1) - 4\,I(x, y)
```

Written as a convolution kernel ([A3](#a3--discrete-convolution)):

```math
L = K * I_g, \qquad
K = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}
```

The weights add up to 0, so a flat region gives exactly $L = 0$.

### 4.3 From edge map to one number: the variance

$L$ is a whole image of values: near 0 in flat areas, with large positive and negative spikes either side of every edge. LectureFrames summarises it with the variance ([A4](#a4--mean-and-variance)):

```math
\mu_L = \frac{1}{WH}\sum_{(x,y) \in \Omega} L(x, y),
\qquad
S(t) = \frac{1}{WH}\sum_{(x,y) \in \Omega} \big( L(x, y) - \mu_L \big)^2
```

```math
\text{sharp}(t) \iff S(t) \ge \tau_b = 50
```

This measure is known in the literature as the *variance of the Laplacian* focus measure (Pech-Pacheco et al., 2000).

### 4.4 Why blur makes S(t) small

In the frequency domain (Fourier transform), a Gaussian blur with width $\sigma$ multiplies each spatial frequency $\omega$ by $e^{-\sigma^2 \lvert\omega\rvert^2 / 2}$, while the Laplacian multiplies it by $-\lvert\omega\rvert^2$:

```math
\widehat{\nabla^2 (G_\sigma * I)}(\omega) = -\lvert\omega\rvert^2 \, e^{-\sigma^2 \lvert\omega\rvert^2/2}\, \hat I(\omega)
```

The Laplacian amplifies high frequencies (fine detail), and blur removes exactly those. So blur removes most of the Laplacian's energy, and by Parseval's theorem the variance (the energy) drops sharply. *This Fourier argument explains the behaviour; the code itself works directly on pixels and computes no Fourier transform.*

### 4.5 Proof it is in the code

[`quality.py` L55–L80](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/quality.py#L55-L80):

| Formula | Code |
|---|---|
| $I_g$ from BGR | `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` |
| $L = K * I_g$ with the 5-point kernel | `laplacian = cv2.Laplacian(gray, cv2.CV_64F)` |
| $S = \mathrm{Var}(L)$ | `return float(laplacian.var())` |
| $S \ge \tau_b$ | `is_sharp=blur_score >= blur_threshold` ([`selector.py` L106](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L106)) |

`cv2.Laplacian` with its default aperture (`ksize=1`) uses exactly kernel $K$. We checked this by applying it to a single bright pixel of value 10, which returns `[[0, 10, 0], [10, -40, 10], [0, 10, 0]]`, which is $10 \cdot K$. The output type `CV_64F` (64-bit float) matters, because the result can be negative and would be clipped to 0 in an 8-bit image.

### 4.6 Worked examples

**One pixel by hand.** A pixel of value 200 with neighbours up = 10, left = 10, right = 200, down = 200:

```math
L = 10 + 10 + 200 + 200 - 4 \times 200 = -380
```

OpenCV returns **−380** for this pixel.

**A step edge.** A row going 10, 10, 10, **200**, 200, 200 has $L$ = 0, 0, **+190, −190**, 0, 0: a positive and a negative spike either side of the edge, and nothing elsewhere.

**Sharp vs blurred text (measured).** A 1280 × 720 white frame with 30 lines of black text, then Gaussian-blurred:

| Blur σ (px) | $S$ | Result against $\tau_b = 50$ |
|---|---|---|
| 0 (sharp) | 1472.9 | sharp ✅ |
| 1 | 132.5 | sharp ✅ |
| 2 | 22.8 | blurry ❌ |
| 4 | 1.4 | blurry ❌ |

Each doubling of blur cuts $S$ by roughly a factor of 6 to 16, as the Fourier argument predicts.

**Limitations.** $S$ includes the person's pixels and depends on resolution. See [#6](https://github.com/ThePlator/LectureFrames/issues/6).

---

## §5 · The clean predicate

**Concept.** A predicate is a true/false statement about an object. A frame is **clean** when both tests pass, a logical AND:

```math
\mathrm{clean}(t) \iff \underbrace{P(t) \le 8.0}_{\text{person-clean}} \ \land\ \underbrace{S(t) \ge 50.0}_{\text{sharp}}
```

**Proof it is in the code.** [`selector.py` L48–L50](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L48-L50):

```python
@property
def is_clean(self) -> bool:
    return self.is_person_clean and self.is_sharp
```

Frames that are not clean are **kept**. They still take part in change detection (§6–§8) and can be chosen by the PARTIAL fallback (§9).

---

## §6 · Change detection: mean absolute difference

### 6.1 Concept

To find where one slide ends and the next begins, compare each sampled frame with the previous one. If they differ a lot, the content changed.

### 6.2 Step 1: shrink with area averaging

Both frames are converted to greyscale and resized to a **320 × 180 thumbnail** with `INTER_AREA`. When shrinking, area interpolation sets each output pixel to the **average of the source pixels it covers**, a box filter. For a 1280 × 720 frame the ratio is exactly 4, so each thumbnail pixel is the mean of a 4 × 4 block:

```math
g(u, v) = \frac{1}{16}\sum_{i=0}^{3}\sum_{j=0}^{3} I_g(4u + i,\ 4v + j)
```

Averaging 16 pixels cuts independent random noise (such as compression noise) by a factor of $\sqrt{16} = 4$ in standard deviation, while large layout changes survive. A 720p frame is exactly 4×, but other resolutions also work, because OpenCV then weights partly covered source pixels by the area of the overlap.

### 6.3 Step 2: mean absolute difference

```math
\Delta(t_i) = \frac{1}{255 \cdot 320 \cdot 180} \sum_{u=0}^{319}\sum_{v=0}^{179} \big\lvert\, g_{t_i}(u, v) - g_{t_{i-1}}(u, v) \,\big\rvert
```

This is the L1 distance ([A6](#a6--distances-the-l1-norm-and-hamming-distance)) divided by its largest possible value.

**Claim: $0 \le \Delta \le 1$.** Each term $\lvert g_t - g_{t-1} \rvert$ lies between 0 and 255. There are $320 \cdot 180$ terms, so the sum lies between 0 and $255 \cdot 320 \cdot 180$. Dividing by that maximum gives $[0, 1]$. It is 0 only for identical thumbnails and 1 only when every pixel flips between pure black and pure white. ∎

### 6.4 Proof it is in the code

[`selector.py` L117–L146](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L117-L146):

| Formula | Code |
|---|---|
| greyscale | `cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)` |
| area-average to 320 × 180 | `cv2.resize(g1, target_size, interpolation=cv2.INTER_AREA)` |
| $\frac{1}{255 \cdot N}\sum \lvert g_t - g_{t-1} \rvert$ | `np.mean(np.abs(g1.astype(np.float32) - g2.astype(np.float32))) / 255.0` |
| unreadable frame counts as fully changed | `return 1.0` |

The cast to `float32` matters. In `uint8` arithmetic, $10 - 200$ would wrap around to 66 instead of giving −190.

### 6.5 What the threshold means

```math
\Delta \gt \tau_c = 0.15 \iff \text{average change} \gt 0.15 \times 255 = 38.25 \text{ grey levels per pixel}
```

**Worked example.** A new slide replaces 40 % of the thumbnail with content that differs by about 120 grey levels, and the rest changes by about 2 from noise:

```math
\Delta = 0.40 \times \tfrac{120}{255} + 0.60 \times \tfrac{2}{255} = 0.188 + 0.005 = 0.193 \gt 0.15 \;\Rightarrow\; \text{new segment}
```

A mouse cursor moving across 1 % of the screen by 200 levels gives $\Delta \approx 0.01 \times 200 / 255 = 0.008$, far below the threshold.

---

## §7 · Change detection: SSIM

Optional, CLI only: `--change-method ssim`. The web app always uses MAD ([#13](https://github.com/ThePlator/LectureFrames/issues/13)).

### 7.1 Concept

The **Structural Similarity Index** (Wang, Bovik, Sheikh & Simoncelli, 2004) compares two images the way people notice differences: by local **brightness**, **contrast** and **structure** (pattern), rather than pixel by pixel. It is computed in a small window around every pixel and then averaged.

### 7.2 Local statistics with a Gaussian window

The window is an 11 × 11 Gaussian with $\sigma = 1.5$, normalised so its weights add up to 1:

```math
w(i, j) = \frac{1}{Z}\, \exp\!\left( -\frac{i^2 + j^2}{2\sigma^2} \right), \quad i, j \in \{-5, \dots, 5\}, \quad \sum_{i,j} w(i, j) = 1
```

The kernel is separable: the 2D kernel is the product of two 1D kernels. The 1D centre weight is 0.266 and the edge weight is 0.001 (measured with `cv2.getGaussianKernel(11, 1.5)`), so pixels more than about 3σ away barely count.

Writing $G * (\cdot)$ for convolution with this window, the local weighted mean, variance and covariance at each pixel are:

```math
\mu_a = G * a, \qquad \mu_b = G * b
```

```math
\sigma_a^2 = G * (a^2) - \mu_a^2, \qquad
\sigma_b^2 = G * (b^2) - \mu_b^2, \qquad
\sigma_{ab} = G * (ab) - \mu_a \mu_b
```

These are the identity "variance = mean of squares − square of mean" from [A4](#a4--mean-and-variance), with a weighted mean in place of the plain mean.

### 7.3 The SSIM formula

SSIM is the product of three comparisons:

```math
l = \frac{2\mu_a\mu_b + C_1}{\mu_a^2 + \mu_b^2 + C_1}, \qquad
c = \frac{2\sigma_a\sigma_b + C_2}{\sigma_a^2 + \sigma_b^2 + C_2}, \qquad
s = \frac{\sigma_{ab} + C_3}{\sigma_a\sigma_b + C_3}
```

With the standard choice $C_3 = C_2 / 2$, the $\sigma_a\sigma_b$ terms cancel when $c$ and $s$ are multiplied:

```math
c \cdot s = \frac{2\sigma_a\sigma_b + C_2}{\sigma_a^2 + \sigma_b^2 + C_2} \cdot \frac{2\sigma_{ab} + C_2}{2\sigma_a\sigma_b + C_2} = \frac{2\sigma_{ab} + C_2}{\sigma_a^2 + \sigma_b^2 + C_2}
```

which gives the form the code computes:

```math
\mathrm{SSIM}(u, v) = \frac{(2\mu_a\mu_b + C_1)(2\sigma_{ab} + C_2)}{(\mu_a^2 + \mu_b^2 + C_1)(\sigma_a^2 + \sigma_b^2 + C_2)}
```

The constants stop division by zero in flat regions:

```math
C_1 = (0.01 \times 255)^2 = 6.5025, \qquad C_2 = (0.03 \times 255)^2 = 58.5225
```

**Range.** The brightness and contrast factors are at most 1 because $2xy \le x^2 + y^2$ (AM–GM), and the structure factor is at most 1 because $\lvert\sigma_{ab}\rvert \le \sigma_a\sigma_b$ (Cauchy–Schwarz). SSIM equals 1 only when the windows are identical. The score LectureFrames uses is the dissimilarity:

```math
\Delta_{\text{ssim}} = \mathrm{clip}_{[0,\,1]}\!\Big( 1 - \frac{1}{320 \cdot 180}\sum_{u,v} \mathrm{SSIM}(u, v) \Big)
```

The clip is needed because SSIM can be slightly negative for anti-correlated windows.

### 7.4 Proof it is in the code

[`selector.py` L149–L196](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L149-L196):

| Formula | Code |
|---|---|
| $C_1, C_2$ | `c1 = (0.01 * 255) ** 2`, `c2 = (0.03 * 255) ** 2` |
| $\mu_a = G * a$ | `mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)` |
| $\sigma_a^2 = G * a^2 - \mu_a^2$ | `sigma1_sq = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq` |
| $\sigma_{ab} = G * (ab) - \mu_a\mu_b$ | `sigma12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2` |
| SSIM map | `ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))` |
| $\mathrm{clip}(1 - \text{mean})$ | `max(0.0, min(1.0, 1.0 - ssim_val))` |

**Why SSIM can be better.** If the lights dim evenly, every pixel drops by the same amount. MAD sees a large difference, but SSIM's structure term $s$ is unchanged and $l$ changes only a little, so SSIM correctly reports "same slide".

---

## §8 · Splitting the video into segments

**Concept.** This is **change-point detection** by thresholding: walk through the sequence, and wherever the change score crosses a threshold, start a new group. The result is a **partition** of the frames: every frame belongs to exactly one segment, and segments don't overlap.

**Exact formulas.**

```math
\text{a boundary is placed before } t_i \iff \Delta(t_i) \gt \tau_c, \qquad i = 1, \dots, N-1
```

If the boundaries fall before samples $b_1 \lt b_2 \lt \dots \lt b_{M-1}$, the segments are

```math
S_1 = \{t_0, \dots, t_{b_1 - 1}\},\ \ S_2 = \{t_{b_1}, \dots, t_{b_2 - 1}\},\ \ \dots,\ \ S_M = \{t_{b_{M-1}}, \dots, t_{N-1}\}
```

The number of segments is one more than the number of threshold crossings: $M = 1 + \lvert \lbrace i : \Delta(t_i) \gt \tau_c \rbrace \rvert$.

**Proof it is in the code.** [`selector.py` L199–L265](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L199-L265):

```python
current_segment = [frames[0]]
for i in range(1, len(frames)):
    diff = diff_fn(prev_frame.file_path, curr_frame.file_path)
    if diff > change_threshold:          # Δ(t_i) > τ_c
        segments.append(current_segment) # close S_k
        current_segment = [curr_frame]   # t_i starts S_{k+1}
    else:
        current_segment.append(curr_frame)
segments.append(current_segment)         # close S_M
```

**Cost.** Exactly $N - 1$ comparisons, $O(N)$. Each comparison works on a 320 × 180 thumbnail, whatever the video's resolution.

**Property used later.** The frame where a boundary is placed is the **first** frame of the new segment. It is often caught mid-transition (a cross-fade), so it is often blurry. §9 accounts for this.

**Worked example.** $\Delta$ values for 8 samples: `–, 0.02, 0.03, 0.41, 0.04, 0.02, 0.36, 0.05`. With $\tau_c = 0.15$, the crossings are at $i = 3$ and $i = 6$, so $M = 3$ segments: $\lbrace t_0, t_1, t_2 \rbrace$, $\lbrace t_3, t_4, t_5 \rbrace$, $\lbrace t_6, t_7 \rbrace$.

---

## §9 · Choosing one frame per segment

**Concept.** Within each segment, choose one representative frame. There are two cases.

### 9.1 At least one clean frame: take the latest

```math
C_k = \{\, t \in S_k : \mathrm{clean}(t) \,\}, \qquad
t_k^* = \max C_k \quad \text{if } C_k \neq \varnothing \quad \Rightarrow \text{ CLEAN}
```

**Why the latest.** On a whiteboard, writing only accumulates until the board is erased, and an erase starts a new segment. So the last clean frame before a boundary shows the **most complete** board. The same goes for slides with bullet points that appear one by one.

### 9.2 No clean frame: lexicographic fallback

```math
t_k^* = \underset{t \in S_k}{\arg\min}\ \big(\, \lnot\,\mathrm{sharp}(t),\ \ P(t),\ \ -S(t) \,\big) \quad \Rightarrow \text{ PARTIAL}
```

Read the key left to right ([A7](#a7--argmin-argmax-and-lexicographic-order)):

1. $\lnot \mathrm{sharp}(t)$ is `False` (0) for sharp frames and `True` (1) for blurry ones. Minimising it puts **all sharp frames first**.
2. Among those, the **lowest person coverage** wins.
3. Ties go to the **sharpest** frame, since minimising $-S$ maximises $S$.

**Claim.** If a segment contains at least one sharp frame, the fallback never picks a blurry one.
**Proof.** Every sharp frame has first key 0 and every blurry frame has first key 1. Lexicographic order decides on the first key whenever the keys differ, so every sharp frame ranks below every blurry frame, and the minimum is sharp. ∎

**Proof it is in the code.** [`selector.py` L272–L331](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L272-L331):

```python
clean_frames = [f for f in segment if f.is_clean]   # C_k
if clean_frames:
    chosen = clean_frames[-1]                       # max C_k (frames are in time order)
    status = "clean"
else:
    chosen = min(segment, key=lambda f: (not f.is_sharp, f.person_area_percent, -f.blur_score))
    status = "partial"
```

`clean_frames[-1]` is $\max C_k$ because the list keeps the frames in time order.

> **Changed in [#16](https://github.com/ThePlator/LectureFrames/pull/16).** The key used to be $(P(t), -S(t))$, without the first entry, and passed frames had $P = 0$. A blurry transition frame (the first frame of the segment, §8) could therefore beat every sharp frame. See [#1](https://github.com/ThePlator/LectureFrames/issues/1).

**Worked example.** A segment with no clean frame:

| Frame | sharp? | $P$ | $S$ | Key | Rank |
|---|---|---|---|---|---|
| Fade frame | no | 0.0 | 25 | (1, 0.0, −25) | 3rd |
| Lecturer left | yes | 20.0 | 900 | (0, 20.0, −900) | **1st** ✅ |
| Lecturer centre | yes | 35.0 | 950 | (0, 35.0, −950) | 2nd |

The whiteboard benchmark is a real example: no frame was clean, and the chosen frame had 47.4 % coverage.

---

## §10 · Merging duplicate picks with a perceptual hash

### 10.1 Concept: perceptual hashing

An ordinary hash (like SHA-256) changes completely if a single pixel changes. A **perceptual hash** does the opposite: **similar-looking images get similar hashes**, so the number of differing bits measures visual difference. LectureFrames uses **pHash**, which is built on the discrete cosine transform.

### 10.2 The discrete cosine transform (DCT)

The DCT rewrites an $N \times N$ image as a sum of cosine patterns of increasing frequency. The 1D DCT-II (the version `scipy.fftpack.dct` uses by default) is

```math
X_k = 2 \sum_{n=0}^{N-1} x_n \cos\!\left( \frac{\pi k (2n + 1)}{2N} \right), \qquad k = 0, \dots, N-1
```

The 2D DCT applies it along the columns, then along the rows. Coefficient $X_{0,0}$ (the DC term) is proportional to the average brightness. Small $(k, l)$ describe the **overall layout**; large $(k, l)$ describe fine detail and noise.

### 10.3 The pHash algorithm

1. Convert to greyscale and resize to $32 \times 32$.
2. 2D DCT → a $32 \times 32$ grid of coefficients $D$.
3. Keep the **lowest-frequency $8 \times 8$ block**: $D_{uv}$ for $u, v \in \lbrace 0, \dots, 7 \rbrace$. This is the layout and drops the detail.
4. Set each bit by comparing with the block's median:

```math
h_{uv} = \big[\, D_{uv} \gt \mathrm{median}\{ D_{u'v'} : 0 \le u', v' \le 7 \} \,\big], \qquad h \in \{0, 1\}^{64}
```

Comparing with the median gives roughly half 1s and half 0s, so the hash ignores overall brightness and contrast, and any constant scale factor in the DCT cancels.

### 10.4 Comparing and grouping

Two selected frames are treated as the **same slide** when their Hamming distance ([A6](#a6--distances-the-l1-norm-and-hamming-distance)) is small:

```math
d_H(h_a, h_b) = \sum_{u,v} h_{a,uv} \oplus h_{b,uv} \le 5 \quad (\text{at most 5 of 64 bits differ})
```

Consecutive picks are grouped in a chain: pick $i$ joins the current group if it matches the **last** member of that group. Each group becomes one pick:

```math
\text{keep} =
\begin{cases}
\text{the last CLEAN member} & \text{if the group has one} \\
\underset{f \in \text{group}}{\arg\min}\ \big(P(f),\ -S(f)\big) & \text{otherwise}
\end{cases}
```

The merged pick's time span runs from the first member's start to the last member's end, and segments are renumbered $1, 2, \dots$

### 10.5 Proof it is in the code

pHash in `imagehash` (the library version installed in the test environment) does exactly steps 1–4:

```python
image = image.convert('L').resize((32, 32), ANTIALIAS)
dct = scipy.fftpack.dct(scipy.fftpack.dct(pixels, axis=0), axis=1)
dctlowfreq = dct[:8, :8]
diff = dctlowfreq > numpy.median(dctlowfreq)
```

LectureFrames calls it in [`selector.py` L378–L445](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/selector.py#L378-L445) (added in [#16](https://github.com/ThePlator/LectureFrames/pull/16), fixing [#2](https://github.com/ThePlator/LectureFrames/issues/2)):

| Formula | Code |
|---|---|
| $h = \text{pHash}(I)$ | `hashes.append(imagehash.phash(img))` |
| $d_H(h_i, h_{\text{last}}) \le 5$ | `if hashes[i] - hashes[groups[-1][-1]] <= max_hash_distance:` (`-` on two hashes counts differing bits) |
| keep last clean | `best = clean[-1]` |
| otherwise $\arg\min(P, -S)$ | `best = min(members, key=lambda f: (f.person_area_percent, -f.blur_score))` |

**Worked example (tested).** Picks A (partial), A (clean), B, A → groups {A, A}, {B}, {A} → output **A (clean), B, A**. The third A is kept because only **consecutive** picks are compared. Merging repeats that come back later is tracked in [#12](https://github.com/ThePlator/LectureFrames/issues/12).

---

## §11 · Output: PDF geometry and timestamps

### 11.1 Fitting a slide into a box without distortion ("contain" scaling)

**Concept.** To fit an image of size $w \times h$ inside a box of size $W_b \times H_b$ **without stretching it**, scale both sides by the same factor, chosen as large as possible while both sides still fit:

```math
s = \min\!\left( \frac{W_b}{w},\ \frac{H_b}{h} \right), \qquad w' = s\,w, \qquad h' = s\,h
```

**Proof that it fits and keeps the shape.** Since $s \le W_b / w$, we get $w' = s w \le W_b$. Since $s \le H_b / h$, we get $h' \le H_b$. Both sides are multiplied by the same $s$, so $w'/h' = w/h$ and the aspect ratio is unchanged. Choosing the *minimum* makes at least one side touch the box exactly, so no larger $s$ would fit. ∎

The image is then centred horizontally: $x = \text{margin} + (W_b - w')/2$.

**Proof it is in the code.** `scale = min(left_w / orig_w, max_img_h / orig_h)` ([`exporter.py` L327](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/exporter.py#L327), notes-right layout) and `scale = min(max_img_w / orig_w, max_img_h / orig_h)` ([L428](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/exporter.py#L428), notes-below layout).

**Worked example (computed).** Pages are landscape A4, $841.89 \times 595.28$ pt (1 pt = 1/72 inch). Slide frame: 1280 × 720.

| Layout | Box $W_b \times H_b$ (pt) | $W_b/w$ | $H_b/h$ | $s$ | Drawn size (pt) |
|---|---|---|---|---|---|
| notes-right | 451.18 × 447.28 | 0.35248 | 0.62122 | **0.35248** | 451.18 × 253.79 (width-limited) |
| notes-below | 661.21 × 250.26 | 0.51657 | 0.34759 | **0.34759** | 444.91 × 250.26 (height-limited) |

Where the notes-right box comes from: margin 32, header 30, footer 28, so the content height is $595.28 - 32 - 30 - (32 + 28) = 473.28$, and the content width is $841.89 - 2 \times 32 = 777.89$. The image column is $0.58 \times 777.89 = 451.18$ wide, and 26 pt are reserved for the link, giving $473.28 - 26 = 447.28$ of height.

### 11.2 Ruled note lines

Lines start 34 pt below the top of the content area and are spaced $\delta = 22$ pt apart. They continue while they stay more than 10 pt above the bottom of the content:

```math
y_k = y_{\text{top}} - 34 - 22k, \qquad k = 0, 1, \dots \quad \text{while } y_k \gt y_{\text{bottom}} + 10
```

For notes-right: $533.28 - 34 - 22k \gt 70 \iff k \lt 19.51$, so $k = 0, \dots, 19$: **20 lines** per page.

### 11.3 Clickable timestamps

Each slide links to its moment in the video. The time is rounded to whole seconds, and any existing `t=` parameter is removed first ([`exporter.py` L66–L82](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/exporter.py#L66-L82)):

```math
t_{\text{link}} = \max\big(0,\ \mathrm{round}(t^*)\big)
```

and the URL gets `t=<t_link>s` appended, using `?` or `&` depending on whether the URL already has a query string.

The displayed label uses the same $h, m, s$ integer division as §1, but drops the hour when $h = 0$ (`02:35` instead of `00:02:35`).

---

## §12 · Input guards

Two numeric limits run before any video data is downloaded ([`downloader.py`](https://github.com/ThePlator/LectureFrames/blob/4104eb3/lectureframes/downloader.py#L151-L210)):

```math
T \le 10{,}800 \text{ s (3 hours)}, \qquad \text{video height} \le 720 \text{ px}
```

The first prevents huge downloads. The second is a yt-dlp format filter `height<=720` that prefers H.264 so OpenCV can decode it. It keeps YOLO, Laplacian and SSIM costs bounded, since they all grow with the number of pixels $WH$. Two exceptions: a source video below 720p is processed at its own lower resolution, and the filter's last fallback is plain `best`, so a video with no format at or below 720p is downloaded at whatever height is available.

---

## Parameter reference

| Symbol | Config field | Default | Section |
|---|---|---|---|
| $\Delta t$ | `frame_interval` | 3.0 s | §1 |
| — | YOLO `conf_threshold` | 0.25 | §2 |
| — | YOLO NMS IoU (Ultralytics default) | 0.7 | §2 |
| — | `batch_size` | 16 | §2 |
| $\tau_p$ | `person_area_threshold` | 8.0 % | §3 |
| $\tau_b$ | `blur_threshold` | 50.0 | §4 |
| $\tau_c$ | `content_change_threshold` | 0.15 | §6, §8 |
| — | thumbnail size | 320 × 180 | §6, §7 |
| $\sigma$, window | SSIM Gaussian | 1.5, 11 × 11 | §7 |
| $C_1, C_2$ | SSIM constants | 6.5025, 58.5225 | §7 |
| — | `duplicate_hash_distance` | 5 bits | §10 |
| $\delta$ | `line_spacing` | 22 pt | §11 |
| — | max duration / height | 10,800 s / 720 px | §12 |

---

## Mathematics that is *not* used

To avoid overstating the project, here is what the code does **not** do:

| Topic | Status |
|---|---|
| Gradient descent / training | Not run. Only used by Ultralytics to train the downloaded YOLO weights (§2). |
| Fourier transform | Not computed. Used on this page only to *explain* why blur lowers $S$ (§4.4). The only transform the code computes is the DCT inside pHash (§10). |
| Optical flow, camera motion | Not implemented. Described in `docs/lectureframes_mathematical_formulation.tex` as future work. |
| Edge density, content masks, weighted scoring | Not implemented ([#5](https://github.com/ThePlator/LectureFrames/issues/5), [#9](https://github.com/ThePlator/LectureFrames/issues/9)). |
| Temporal median compositing | Not implemented ([#10](https://github.com/ThePlator/LectureFrames/issues/10)). |
| Calculus theorems such as Stokes' or Green's theorem | Not used anywhere. The only calculus is Taylor series, used to derive the Laplacian kernel (§4.2). |
| Statistical models / probability at runtime | None. Every decision is a fixed threshold or an ordering. The probability formula in §1 explains sampling behaviour and is not computed by the code. |

---

## Planned mathematics (roadmap)

These are **proposals**, tracked in [#17](https://github.com/ThePlator/LectureFrames/issues/17). Each issue contains the full formulas and worked examples.

| Issue | Idea | Key formula |
|---|---|---|
| [#3](https://github.com/ThePlator/LectureFrames/issues/3) | Measure accuracy | precision, recall, $F_1$ |
| [#5](https://github.com/ThePlator/LectureFrames/issues/5) | Content-aware occlusion | $O = \lvert M_p \odot M_c \rvert / \lvert M_c \rvert$ |
| [#6](https://github.com/ThePlator/LectureFrames/issues/6) | Masked, fixed-size sharpness | $S_{bg} = \mathrm{Var}_{M_p = 0}(L)$ |
| [#7](https://github.com/ThePlator/LectureFrames/issues/7) | Person-masked change detection | weighted MAD $\Delta_{bg}$ |
| [#8](https://github.com/ThePlator/LectureFrames/issues/8) | Catch slow fades | anchor distance $d(g_t, g_{a_k})$ |
| [#9](https://github.com/ThePlator/LectureFrames/issues/9) | Composite frame score | $F = D \cdot \tilde S \cdot (1 - O)^2$ |
| [#10](https://github.com/ThePlator/LectureFrames/issues/10) | Whiteboard reconstruction | per-pixel temporal median |
| [#11](https://github.com/ThePlator/LectureFrames/issues/11) | Adaptive sampling | $\Pr(\text{catch}) = \min(1, w/\Delta t)$, bisection |

---

## References

1. **Greyscale weights:** ITU-R Recommendation BT.601. OpenCV documentation, *Color conversions*.
2. **Laplacian:** OpenCV documentation, `cv2.Laplacian`. Finite-difference derivation: any numerical analysis text, e.g. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, 2007.
3. **Variance of the Laplacian as a focus measure:** Pech-Pacheco, Cristóbal, Chamorro-Martínez & Fernández-Valdivia, *Diatom autofocusing in brightfield microscopy: a comparative study*, ICPR 2000.
4. **SSIM:** Wang, Bovik, Sheikh & Simoncelli, *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE Transactions on Image Processing 13(4), 2004.
5. **pHash:** N. Krawetz, *Looks Like It* (hackerfactor.com, 2011), the method the `imagehash` library cites. DCT-II: SciPy documentation, `scipy.fftpack.dct`.
6. **YOLOv8, NMS defaults:** Ultralytics documentation, *Predict mode* arguments (`conf`, `iou`, `classes`).
7. **Area interpolation:** OpenCV documentation, `cv2.resize` with `INTER_AREA`.
