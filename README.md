# The Omega Axis: the sample space that diffusion figures leave out

Final project for *Mathematical Principles of Diffusion Models* (430.659-006, Fall 2026), an interactive visualization website.

**Live page:** https://ohjoonhee.github.io/omega-axis/

A sampler is a function of two arguments, $X(t,\omega)$: the time $t$ and the outcome $\omega$ of all its randomness. Lecture figures fix $\omega$ and draw a path. Lecture theorems fix $t$ and state a law. This page draws the whole sheet over the $(t,\Omega)$ plane in 3D, for an exact toy model and for a real DDPM, and uses it to read the lecture's claims about the probability flow ODE, the reverse SDE and the $\eta$-family.

## 1. Topic and mathematical background

**The sample space.** Every random object in the course lives on a probability space $(\Omega,\mathcal F,\mathbb P)$. A sampler run is a map $X:[0,T]\times\Omega\to\mathbb R^d$, where $\omega$ holds the start $x_T$ and every kick $z_1,\dots,z_K$ the sampler adds. Fixing $\omega$ gives a sample path $t\mapsto X_t(\omega)$. Fixing $t$ gives a random variable $\omega\mapsto X_t(\omega)$ with law $p_t$.

**The η-family (Lecture 3, slide 71).** For every $\eta\ge 0$,

$$d\bar x=\Big[f-\tfrac{1+\eta^2}{2}\,g^2\,\nabla\log p_t(\bar x)\Big]dt+\eta\,g\,d\bar w$$

passes through every marginal $p_t$. $\eta=0$ is the probability flow ODE (DDIM), $\eta=1$ is the reverse-time SDE (DDPM). "The marginals do not pick out a process."

**Marginals, not paths (slide 62).** $\bar x(t)\sim p_t$ for every $t$ is proved; $\bar x(\cdot)=x(\cdot)$ is not claimed. On the sheet: a statement "in law" is a statement about each time slice after sorting it; a statement "almost surely" is a statement about the sheet itself.

**The ODE holds quantiles (slide 70).** In one dimension each probability-flow path keeps its particle at a fixed quantile of $p_t$, so the $\eta=0$ sheet is exactly the quantile surface $(t,u)\mapsto Q_t(u)$.

**The bar in $d\bar w$ (slide 61).** In Anderson's theorem $\bar w$ is determined by the forward path; in sampling it is fresh noise: "same equation, new noise".

**Discretisation.** Every sampler on the page is the DDIM $\eta$-family step. With $x_t=\alpha_t x_0+\sigma_t\varepsilon$, log-SNR $\lambda=\log(\alpha/\sigma)$, a step from $t$ to a less noisy $s$ is

$$x_s=\alpha_s\hat x_0+\sqrt{\sigma_s^2-c^2}\,\hat\varepsilon+c\,z,\qquad c=\eta\,\sigma_s\sqrt{1-e^{2(\lambda_t-\lambda_s)}},$$

which is the $\eta$-family above in the small-step limit.

**Memory of the start.** To compare samplers outcome by outcome we use

$$\text{memory}(\eta)=1-\frac{\mathbb E\,\|X_0^\eta(\omega)-X_0^0(\omega)\|^2}{\mathbb E\,\|X_0^\eta(\omega)-X_0^0(\omega')\|^2},\qquad\omega'\text{ independent of }\omega,$$

where both runs of $\omega$ share the start and the kicks. 1 means the same end as the ODE from the same start; 0 means no closer than a stranger. The denominator is computed over all pairs.

## 2. How to use the page

- **The sheet (top).** Each line is one outcome $\omega$ of 160, coloured by the quantile of its start. Drag to rotate; click, then scroll, to zoom; hover a line to read its values.
- **Sampler η.** Slide from 0 (ODE) to 1 (SDE). The paths are recomputed in the browser with the exact denoiser.
- **Sort each time slice.** Moves every point along $\Omega$ to its rank in its slice. A sorted sheet shows only the laws $p_t$. The SDE sheet relaxes into the ODE's surface while its colours stay scrambled.
- **Fix ω / The sheet / Fix t.** Camera presets for the two cuts of $X(t,\omega)$.
- **Height.** The state $x_t$, or the guess $\hat x_0=\mathbb E[x_0\mid x_t]$.
- **Time slice.** Moves the slice plane; the readouts show the order kept, the distance to the exact quantiles before and after sorting, and the rank correlation between start and end.
- **A real DDPM.** The same sheet for 40 outcomes of a real model. Hover a line to see the noisy state and the model's guess at that time, and the whole slice as a strip.
- **Same law, different faces.** Hover the principal-component scatter to see the ODE and SDE faces of one outcome.

## 3. Implementation

```
site/                 the web page (static files, no build step)
  index.html          text, layout, styles
  core.js             exact-score engine: Gaussian-mixture denoiser, VP schedule, DDIM-eta step
  omega.js            the toy process X(t, omega), sorting, quantiles, memory metric
  view3d.js           Sheet3D: the 3D sheet with three.js r128 (lines, sorted envelope, slice, hover)
  app.js              page wiring and 2D charts
  tools/toy_numbers.js  computes every toy number the page quotes -> assets/toy.json
  assets/             real-model sprites and real.json (made by realmodel/make_assets.py)
realmodel/
  omega_runs.py       all real-model experiments, one autonomous pipeline -> report.json
  make_assets.py      turns the run into JPEG sprites and real.json for the page
```

**Toy.** Data $0.6\,\mathcal N(-1,0.25^2)+0.4\,\mathcal N(1,0.25^2)$, variance-preserving path, uniform log-SNR grid from $-5$ to $6$, exact denoiser in closed form, starts at the exact quantiles of $p_T$, kicks from per-outcome seeded generators. Everything runs in the browser in a few milliseconds.

**Real model.** [`google/ddpm-celebahq-256`](https://huggingface.co/google/ddpm-celebahq-256) (Ho et al. 2020; 113.7M parameters, linear $\beta$ from $10^{-4}$ to 0.02, 1,000 steps, $\varepsilon$-prediction), sampled with our own $\eta$-family on 100 trailing steps ($t=999,989,\dots,9$) and no clipping inside the update, in fp16 on one RTX A6000. Each outcome owns seeded generators for its start and its kicks, so runs that share $\omega$ share them exactly. Experiments:

- `sheet`: 40 outcomes on a quarter circle $x_T(\theta)=\cos\theta\,a+\sin\theta\,b$ (each start exactly $\mathcal N(0,I)$) with independent kicks, for $\eta\in\{0,0.1,0.25,0.5,1\}$; images at 13 checkpoints and the low-resolution guess at every step.
- `law`: 512 independent outcomes, each with $\eta=0$ and $\eta=1$.
- `memory`: the first 128 of those outcomes with $\eta\in\{0.05,0.1,0.2,0.35,0.5,0.75\}$, and with $\eta=1$ inside one of five windows of 20 steps.
- `bar`: forward-noise 8 generated faces with recorded noise, recover the reverse-time kicks, and rerun the reverse SDE with those kicks, with fresh kicks, and the ODE; plus DDIM inversion.

**Reproduce.**

```bash
# real model (GPU), about one hour on an RTX A6000
python realmodel/omega_runs.py --preflight --out outputs/preflight   # CPU check, fake noise model
python realmodel/omega_runs.py --batch 100 --out outputs/run
python realmodel/make_assets.py outputs/run site/assets --tile 96
# toy numbers and the page
node site/tools/toy_numbers.js
cd site && python3 -m http.server 8000                                # open http://localhost:8000
```

Python packages: `torch`, `diffusers`, `accelerate`, `numpy`, `pillow` (versions in `realmodel/requirements.lock.txt`).

## 4. Observations

Toy numbers come from `site/tools/toy_numbers.js` (2,000 outcomes, 240 steps; written to `site/assets/toy.json`). Real-model numbers come from `report.json` of the run, through `site/assets/real.json`.

**The ODE sheet is the quantile surface (toy).** At all 241 time slices, no neighbour pair along $\Omega$ changes order, and the sheet stays within 0.0091 of the exact quantile function $Q_t(u)$ (discretisation error only). The cliff at the data end sits at $u=0.600$, the weight of the left mode: the start alone decides the outcome.

**The SDE sheet is shredded but has the same slices (toy).** From step 40 on, 969 to 1,021 of the 1,999 neighbour pairs are out of order at every slice (a random shuffle gives about half). The unsorted distance to $Q_t$ is 1.03 to 1.13; after sorting each slice it is 0.013 to 0.050, the sampling noise of 2,000 points. Sorting restores the law, not the outcomes.

**η sets how fast the start is forgotten (toy).** Memory is 1.00, 0.91, 0.76, 0.59, 0.43, 0.27, 0.16, 0.09, 0.05, 0.03, 0.01 at $\eta=0,0.1,\dots,1$; the rank correlation between start and end follows it (1.00 to 0.02).

**Kicks before the commitment decide (toy).** With $\eta=1$ inside one window and $\eta=0$ elsewhere, windows below log-SNR $-0.6$ leave a memory of 0.11 to 0.12, the window from $-0.6$ to 1.6 leaves 0.46, and windows above 1.6 leave 0.99 and 1.00.

**The real ODE sheet is a smooth morph.** Along the quarter circle in noise space, the final face's coordinate from face A to face B rises from 0.00 to 1.00 with none of the 39 neighbour pairs out of order and no step larger than 0.031. With $\eta=0.1$, 10 of 39 pairs are out of order; with $\eta=1$, 23 (a random shuffle gives 19.5 on average). By step 30 of 100 ($t=699$) the ODE sheet already spans 0.03 to 0.97 of the way from A to B.

**η sets how fast a real face forgets its start, but more slowly than the toy.** Memory is 0.99, 0.97, 0.91, 0.80, 0.67, 0.49, 0.35 at $\eta=0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1$ (128 outcomes). At $\eta=1$ the toy keeps 0.01; the faces keep 0.35.

**Early kicks decide (real).** With $\eta=1$ inside one window of 20 steps and $\eta=0$ elsewhere, the memory is 0.38 for steps 0 to 20 ($t=999$ to 809), 0.80 for steps 20 to 40, 0.95 for steps 40 to 60, and 0.99 and 1.00 for the last two windows.

**Nearly the same law, different faces (real).** For 512 outcomes run with $\eta=0$ and with $\eta=1$, the two faces of one outcome are 0.549 apart (RMSE at 64×64), against 0.669 for two different outcomes: different people, but not strangers. The two sets of faces are close in law but not equal. Along the first principal component, $W_1$ between the ODE faces and the SDE faces is 7.0, against 2.5 between two halves of one sampler's faces; the spread of the mean brightness is 0.246 for the ODE and 0.301 for the SDE. The theorem assumes the exact score, a start drawn from $p_T$ and continuous time, and this run has none of the three.

**The bar in $d\bar w$ (real).** For 8 generated faces noised forward with recorded noise, the reverse SDE driven by the recovered kicks returns to the face within 0.009 to 0.014. With fresh kicks from the same $x_T$ it ends 0.48 to 0.87 away, and the ODE from the same $x_T$ ends 0.50 to 1.08 away, as far as an unrelated face (0.49 to 0.87). DDIM inversion followed by the ODE returns within 0.036 to 0.175.

## 5. Limitations

- One axis cannot show all of $\Omega$. The page orders outcomes by one coordinate (the start quantile in the toy, the angle $\theta$ for the faces); the kicks sit "behind" each point.
- The real sheet's height is a one-dimensional summary of a 196,608-dimensional state: the projection of the model's guess, at 32×32 pixels, onto the line from face A to face B.
- Distances between faces are pixel RMSE at 64×64, not a perceptual metric.
- The real model's numbers come from one 100-step grid in fp16; the toy's are exact up to the step size.

## 6. References

- Lecture 3, Score SDE Framework: slides 61, 62, 70, 71, 83. Lecture 9, Learning Fast Generators from Scratch, p. 12. Midterm 1, Problem 4.
- B. D. O. Anderson (1982). Reverse-time diffusion equation models. *Stochastic Processes and their Applications* 12(3), 313–326.
- J. Ho, A. Jain, P. Abbeel (2020). Denoising diffusion probabilistic models. NeurIPS.
- J. Song, C. Meng, S. Ermon (2021). Denoising diffusion implicit models. ICLR.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole (2021). Score-based generative modeling through stochastic differential equations. ICLR.
- three.js r128 and KaTeX 0.16.9, loaded from cdnjs.
