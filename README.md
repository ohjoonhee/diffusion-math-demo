# The Diffusion Loss on a Finite Training Set

Final project for *Mathematical Principles of Diffusion Models* (430.659-006, Fall 2026), an interactive visualization website.

**Live page:** https://ohjoonhee.github.io/diffusion-math-demo/ (the project page) · https://ohjoonhee.github.io/diffusion-math-demo/notes.html (the long form: method, every number, limits, references)

The site has two pages. `index.html` reads like a paper's project page: a summary, six numbered steps with the equations, and four live demos between the text (the project was first named *The Omega Axis*; `notes.html` keeps that name). `notes.html` is the earlier long-form page with more measurements (other models reading the same noise, the 3D sheet of sample paths, the start test). Both use the same data.

**The message.** The lectures take every expectation under the data distribution $p_\text{data}$, which nobody can write down. Training takes it under a finite set of photos. With that one substitution the best guess of the clean image, $\mathbb E[x_0\mid x_t]$, becomes a weighted average of the training photos, and a sampler that uses it can only return training photos. The page has four demos:

1. **The weighted average on a map.** For a real DDPM and its 30,000 CelebA-HQ training photos (60,000 with mirror images), the exact minimizer of the loss is computed and drawn on a map of the photos, next to the trained network's guess from the same noisy image. The average ends on one photo; the network goes where there is no photo.
2. **The exact minimizer copies; the network does not.** Both are run to the end from the same starting noise.
3. **A larger training set does not change the ending.** The same noisy images are read against random training sets of 600, 6,000 and 60,000 photos.
4. **Why does the network not copy?** This is an open question. The demo illustrates one hypothesis: the same weighted average, computed patch by patch.

The sections below were written before the page took this order. Their "Scene 1", "Scene 2", "Scene 3" and "Scene 4" are Demo 1, Demo 3, Demo 2 and Demo 4 of the page.

## 1. Topic and mathematical background

**The minimizer of the loss as computed.** The denoising loss is a regression, so its minimizer over all functions is the posterior mean $\mathbb E[x_0\mid x_t]$ (Lecture 2, slide 41; the same "weighted average of the data" as the optimal decoder of Lecture 1, slide 20). The theorems of Lecture 3 take this expectation under $p_\text{data}$. The loss that is computed takes it under the empirical distribution $\hat p=\frac1N\sum_i\delta_{x_i}$ of the training set, and then it has a closed form:

$$\hat x_0^\star(x_t)=\sum_{i=1}^N w_i(x_t)\,x_i,\qquad w_i(x_t)=\operatorname{softmax}_i\!\Big(-\frac{\|x_t-\alpha_t x_i\|^2}{2\sigma_t^2}\Big).$$

We count the photos that still matter with $N_\text{eff}=\exp(-\sum_i w_i\log w_i)$. A sampler driven by $\hat x_0^\star$ returns the empirical distribution: it can only output training photos (Karras et al. 2022, Appendix B; the time at which the weights collapse onto one photo is the collapse time of Biroli et al. 2024). The claim of the page is narrow: the theorems are about $p_\text{data}$ and stay true; the loss we write down and compute has a known minimizer that can only copy; a trained network does not reach it.

**The Gaussian denoiser.** The linear filter $\hat x_0=\mu+\Sigma(\Sigma+\tfrac{\sigma_t^2}{\alpha_t^2}I)^{-1}(x_t/\alpha_t-\mu)$, with $\mu,\Sigma$ the mean and covariance of the photos, is the exact denoiser of the Gaussian with those moments. It is the baseline for "how much does a reader need to know about faces".

**The prior mismatch (Lecture 3, slide 23).** $D_\text{KL}(p_T\,\|\,\mathcal N(0,I))\le\tfrac12\,\text{SNR}(T)\,\mathbb E\|x_0\|^2$. For this model $\text{SNR}(T)=4.04\cdot10^{-5}$ and $\mathbb E\|x_0\|^2=69{,}666$, so the bound is 1.4 nats, not zero.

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

### The demo (`index.html`)

- **Scene 1, the map.** The floor holds the 30,000 training photos as dots. A separate image encoder decides only where each photo sits: SigLIP2 (`google/siglip2-base-patch16-256`) embeds the photos and UMAP (cosine distance, 15 neighbours, seed 0) lays the embeddings out in two dimensions, so photos that look alike sit together. Height above the floor is time $t$. The small faces are the 600 training photos with the most weight for this starting noise, each as bright as its weight $w_i$, which is computed on pixels. The orange pin is the loss's exact answer $\hat x_0^\star$: it stands at the weight-weighted centre of the dots, so it lands exactly on one dot when the weights collapse onto one photo. The blue pin is the trained network's guess from the same noisy image, embedded by the same encoder and placed by UMAP's transform; its path is drawn from the first time its guess is as close to a training photo (encoder cosine) as the least close of the network's final faces, because earlier guesses are blurs. When the paths settle, two lenses show the two end points from above, magnified. The encoder and UMAP carry no part of the result: UMAP is not linear, distances between clusters mean nothing, and copy or not is decided by pixel RMSE in scene 3. **Pause** or drag **noise → image** to stop at any time; **Another start** switches between 12 starting noises; **Map / Wall** switches to the same photos as a grid ordered by weight. The orange number is $N_\text{eff}=\exp(\text{entropy of }w)$, the effective number of photos that carry the average.
- **Scene 2, a hundred times more photos.** Three tiles show the exact answer for training sets of 600, 6,000 and 60,000 photos at the same time $t$, with the effective number of photos under each. The chart shows the three counts over time with a cursor at the current $t$. The scene plays by itself and moves to the next starting noise after each run; **Pause** and the slider stop it.
- **Scene 3, one copies, one creates.** Two rows of 12 faces from the same 12 starts: the sampler with the trained network, and the same sampler with the exact answer. Every 1.1 s each face is swapped for its nearest training photo and back. The lower row does not change, because its outputs are training photos. **Pause** stops the swap; press and hold the rows to hold the training photos.
- **Scene 4, average patch by patch.** Four cards choose the window: the whole image (the loss's exact answer) or a window of 23, 11 or 5 pixels. The rows show the sampler's outputs for 12 starting noises, a map of which training photo each pixel leans on most (one colour per photo), and the nearest training photo of each output. The page cycles through the cards until one is clicked.

### The long form (`notes.html`)

- **The question at the top.** One noisy image $x_t$ from a sampling run, and two guesses of the clean image behind it. Pick the one you think is the exact minimizer of the loss; the page then names them.
- **Time, from noise to image.** After the answer, the slider moves along the run. The readouts give $N_\text{eff}$ and the weight of the leading photo; the chart shows $N_\text{eff}$ on a log scale for this outcome and for all 128.
- **Another outcome ω.** 24 thumbnails switch the start $x_T$.
- **Part one.** The grid shows, for 12 starts, the network's face, its nearest training photo, the output of the sampler with the exact minimizer, and the training photo that this output equals. The chart below compares the three denoisers on the same $x_t$.
- **Part two.** The same 12 starts read by six readers, and a table of their agreement.
- **The sheet (Part three).** The same sheet as Scene 4 with more controls: **Width of each point**, **Height** (the state $x_t$ or the guess $\hat x_0$), and **Time slice** with readouts of the order kept and the distance to the exact quantiles before and after sorting.
- **A real DDPM.** The same sheet for 40 outcomes of a real model. Hover a line to see the noisy state and the model's guess at that time, and the whole slice as a strip.
- **Which hypothesis breaks.** Hover the principal-component scatter to see the ODE and SDE faces of one outcome. The table changes one hypothesis of the theorem at a time: the start, the step count.

## 3. Implementation

```
site/                 the web page (static files, no build step)
  index.html          the demo: four scenes, layout, styles
  demo.js             the demo's four scenes (reads copier.json, wall.json, local.json)
  notes.html          the long form: text, layout, styles
  core.js             exact-score engine: Gaussian-mixture denoiser, VP schedule, DDIM-eta step
  omega.js            the toy process X(t, omega), sorting, quantiles, memory metric
  view3d.js           Sheet3D: the 3D sheet with three.js r128 (lines, sorted envelope, slice, hover)
  app.js              notes.html: page wiring and 2D charts for the sheet
  copier.js           notes.html: the question at the top, Part one, Part two and the start test (reads copier.json, readers.json, start.json)
  tools/toy_numbers.js  computes every toy number the page quotes -> assets/toy.json
  assets/             real-model sprites and real.json (made by realmodel/make_assets.py)
realmodel/
  omega_runs.py       all real-model experiments, one autonomous pipeline -> report.json
  make_assets.py      turns the run into JPEG sprites and real.json for the page
  prep_data.py        decodes the CelebA-HQ 256 parquet copy into one uint8 array
  copier_runs.py      Part one: exact minimizer, Gaussian denoiser and network on 128 outcomes -> copier.json, sprites
  wall_runs.py        Scenes 1 and 2: the weights of the 600 heaviest photos at 31 times, and the same for random training sets of 600 and 6,000 -> wall.json, sprites; --dump keeps the full weights for map_runs.py
  map_runs.py         Scene 1: SigLIP2 embeddings of the training photos, their UMAP layout, and the two paths on it -> wall.json (map), floor.bin; --model takes another encoder
  map_compare.py      compares maps made with different encoders -> compare.json, one picture of each floor
  local_runs.py       Scene 4: the weighted average with a local window, on 64x64 photos -> local.json, sprites
  readers_runs.py     Part two: the same starts through NCSN++ (VE), NCSN++ FFHQ and the church DDPM
  make_readers_assets.py  agreement between readers -> readers.json
  start_test.py       the start and step-count controls for the law of eta = 0 and eta = 1
  make_start_assets.py    bootstrap standard errors -> start.json
```

**Toy.** Data $0.6\,\mathcal N(-1,0.25^2)+0.4\,\mathcal N(1,0.25^2)$, variance-preserving path, uniform log-SNR grid from $-5$ to $6$, exact denoiser in closed form, starts at the exact quantiles of $p_T$, kicks from per-outcome seeded generators. Everything runs in the browser in a few milliseconds.

**Real model.** [`google/ddpm-celebahq-256`](https://huggingface.co/google/ddpm-celebahq-256) (Ho et al. 2020; 113.7M parameters, linear $\beta$ from $10^{-4}$ to 0.02, 1,000 steps, $\varepsilon$-prediction), sampled with our own $\eta$-family on 100 trailing steps ($t=999,989,\dots,9$) and no clipping inside the update, in fp16 on one RTX A6000. Each outcome owns seeded generators for its start and its kicks, so runs that share $\omega$ share them exactly. Experiments:

- `sheet`: 40 outcomes on a quarter circle $x_T(\theta)=\cos\theta\,a+\sin\theta\,b$ (each start exactly $\mathcal N(0,I)$) with independent kicks, for $\eta\in\{0,0.1,0.25,0.5,1\}$; images at 13 checkpoints and the low-resolution guess at every step.
- `law`: 512 independent outcomes, each with $\eta=0$ and $\eta=1$.
- `memory`: the first 128 of those outcomes with $\eta\in\{0.05,0.1,0.2,0.35,0.5,0.75\}$, and with $\eta=1$ inside one of five windows of 20 steps.
- `bar`: forward-noise 8 generated faces with recorded noise, recover the reverse-time kicks, and rerun the reverse SDE with those kicks, with fresh kicks, and the ODE; plus DDIM inversion.

**Exact minimizer (`copier_runs.py`).** The 30,000 photos come from the Hub copy `korexyz/celeba-hq-256x256`; mirror images count as training data because the released training script flips each photo at random (`run_celebahq.py`, `randflip=1`), so there are 60,000 candidates. All photos sit on the GPU as one 30,000×196,608 float32 matrix (23.6 GB); the weights need one matrix product per step, and are computed again in float64 for the 256 leading photos. For 128 outcomes (seeds 1000 to 1127) the script (a) runs the network's DDIM sampler ($\eta=0$, 100 steps) and evaluates $\hat x_0^\star$ and the Gaussian denoiser on the network's own $x_t$ at every step, and (b) runs the same sampler from the same $x_T$ with $\hat x_0^\star$, and with the Gaussian denoiser, in the network's place. The Gaussian denoiser is exact: it uses the eigen-decomposition of the 30,000×30,000 Gram matrix of the centred photos.

**Other readers (`readers_runs.py`).** `google/ncsnpp-celebahq-256` and `google/ncsnpp-ffhq-256` (Song et al. 2021, variance exploding) and `google/ddpm-church-256`. Outcome $i$ gets the same $\varepsilon_i$ in every reader. The VP start $x_T=\varepsilon$ is the VE state $x=\tfrac12+\sigma_0\varepsilon$ on $[0,1]$ images with $\sigma_0=\sigma_T/2\alpha_T=78.7$; from there the VE probability flow ODE is integrated to $\sigma=0.01$ with 200 exponential Euler steps. Two things had to be fixed. The diffusers checkpoint stores the Fourier time embedding as `time_proj.W`, which the loader drops; the script copies it in. And the network's noise estimate at high $\sigma$ has unit RMS to within 0.0006 whatever the start, while the RMS of $\varepsilon_i$ varies by 0.0016; over a path that starts at $\sigma=78.7$ this leaves visible noise in the outcomes with a large $\|\varepsilon_i\|$ and removes too much in the others (a Heun solver gives the same result, so it is not a step-size error). While $\sigma>2$ the script rescales the noise estimate to the RMS that $\varepsilon_i$ implies (`--ve_norm rho`).

**Start test (`start_test.py`).** $\eta=0$ and $\eta=1$ from the standard start $\mathcal N(0,I)$ and from exact draws of $p_T$ (a random training photo noised to $t=999$ with the same $\varepsilon$), 256 outcomes with 100 steps; and the standard start with 1,000 steps, 64 outcomes.

**Reproduce.**

```bash
# real model (GPU), about one hour on an RTX A6000
python realmodel/omega_runs.py --preflight --out outputs/preflight   # CPU check, fake noise model
python realmodel/omega_runs.py --batch 100 --out outputs/run
python realmodel/make_assets.py outputs/run site/assets --tile 96
# parts one and two, and the start test (photos: huggingface-cli download korexyz/celeba-hq-256x256 --repo-type dataset)
python realmodel/prep_data.py data/celebahq256 data/celebahq256_u8.npy
python realmodel/copier_runs.py data/celebahq256_u8.npy outputs/copier            # 14 minutes; add --preflight for the CPU check
python realmodel/wall_runs.py data/celebahq256_u8.npy outputs/wall --dump outputs/wall/dump.npz   # 1 minute; same seeds and run as copier_runs.py
python realmodel/map_runs.py data/celebahq256_u8.npy outputs/wall/dump.npz outputs/wall/wall.json outputs/map   # 3 minutes; needs transformers and umap-learn; add --preflight for the CPU check
python realmodel/local_runs.py data/celebahq256_u8.npy outputs/local --n 12       # add --preflight for the CPU check
for w in ve ve_ffhq church; do python realmodel/readers_runs.py outputs/readers --which $w --ve_norm rho --tag _$w; done
python realmodel/make_readers_assets.py outputs/copier outputs/readers site/assets/readers.json
python realmodel/start_test.py data/celebahq256_u8.npy outputs/start-test
python realmodel/make_start_assets.py outputs/start-test site/assets/start.json data/celebahq256_u8.npy
cp outputs/copier/copier.json outputs/copier/assets/*.jpg outputs/readers/reader_*.jpg outputs/wall/wall.json outputs/wall/assets/*.jpg outputs/local/local.* outputs/local/local_src.png site/assets/
# toy numbers and the page
node site/tools/toy_numbers.js
cd site && python3 -m http.server 8000                                # open http://localhost:8000
```

Python packages: `torch`, `diffusers`, `accelerate`, `numpy`, `pillow`, `pyarrow` (versions in `realmodel/requirements.lock.txt`). `map_runs.py` also needs `transformers` (run with 5.20.2) and `umap-learn` (0.6.0), and `timm` (1.0.32) for DINOv3.

## 4. Observations

**The exact minimizer collapses onto one photo while $x_t$ is still noise to the eye (real).** Along the network's own sampling run, the median $N_\text{eff}$ over 128 outcomes is 24,463 of 60,000 at $t=999$, 8,180 at $t=959$, 1,214 at $t=919$, 336 at $t=899$, 31 at $t=859$, 4.0 at $t=799$, 2.0 at $t=759$ and 1.12 at $t=699$; it is below 1.05 from $t=679$ on. An outcome first drops below two photos at step 24 of 100 at the median (range 12 to 45).

**A hundred times more photos do not change the ending (real).** For 12 starts, the noisy images of the network's run are read against random training sets of 600 and 6,000 candidates (photos with their mirror images) and against all 60,000. Early in the run the effective number of photos scales with the size of the set: at $t=999$ it is 260, 2,179 and 22,429 for the first start. The time at which fewer than two photos carry the average does not: its median is $t=794$, $784$ and $769$, so a hundred times more photos move it by 25 of 1,000 steps, and in 6 of the 12 starts the largest set ends sooner than the smallest. Before this run we predicted a shift of about 50 steps per tenfold step, from the assumption that the count scales with the set at all times; the run refutes that assumption near the end. More photos also give a closer photo, and a closer photo wins faster.

**On a map by visual similarity, the photos that carry the average are scattered, and the two answers end in different places (real; the layout is an illustration).** `map_runs.py` lays the 30,000 photos out with SigLIP2 and UMAP and keeps every weight in pixel space. (1) In all 12 starts the weighted centre of the dots ends exactly on one photo's dot (distance 0.0000 in map units, where the map is 2 units wide). (2) While about 100 photos still carry the average ($N_\text{eff}$ between 30 and 300), those photos are not neighbours on the map: their weighted spread is 0.42 to 1.06 of the spread of the whole training set (median 0.78 over 46 time stops in 12 starts). Nearness in pixels, which sets the weights, is not nearness to the encoder. (3) The network's final face is placed 0.0009 to 0.0124 map units from the nearest dot (median 0.0018; training photos are a median 0.0017 from their nearest neighbour), and 0.06 to 1.46 units from the photo the average ends on (median 0.16). By the encoder's cosine, the network's final faces are 0.80 to 0.89 similar to their nearest training photo (median 0.86), less than training photos are to their nearest other photo (median 0.93; 10th percentile 0.89). Limits: one encoder, one UMAP seed, 12 starts; positions of blurry early guesses are unreliable; the map is a drawing aid and no claim on the page rests on it.

**The map does not depend much on the encoder (SigLIP2, DINOv3, DINOv2).** `map_runs.py --model` was run again with DINOv3 ViT-B/16 (`timm:vit_base_patch16_dinov3.lvd1689m`, CLS token) and DINOv2 ViT-B/14 with registers (`facebook/dinov2-with-registers-base`, CLS token), with the same photos at 256 px, the same UMAP settings and the same pixel-space weights; `map_compare.py` compares the runs. All three maps have the same shape: two large islands with a wide gap. In all three the weighted centre ends exactly on one photo's dot in 12 of 12 starts. The spread of the photos that carry the average when $N_\text{eff}$ is near 100 has a median of 0.81 (SigLIP2), 0.75 (DINOv3) and 0.79 (DINOv2) of the whole set's spread; DINOv3 is lower than SigLIP2 in 7 of 12 starts. The weighted percentile of those photos' nearness to the photo the average ends on (0.5 is chance) is 0.65, 0.69 and 0.66 in the encoder and 0.62, 0.62 and 0.63 on the map. The network's final faces are less close to their nearest training photo than training photos are to each other in every encoder (median cosine 0.86 against 0.93, 0.67 against 0.78, 0.77 against 0.86). The training photo nearest to a network face is a different photo in every pair of encoders for all 12 faces, which is one more reason the page keeps the copy test in pixels. With DINOv3 the network's blurry early guesses are further from the photos, so its path is drawn later (from $t=739$ in one start, against $t=899$ at the latest with SigLIP2). The page keeps SigLIP2. Limits: 12 starts, one UMAP seed per encoder, and the differences between encoders are smaller than the differences between starts.

**A local window stops the copying (illustration, 64×64).** Scene 4 runs the same sampler with the weighted average computed per pixel from a window around it (`local_runs.py`; 12 starts, 50 steps, 60,000 candidates at 64×64). With the whole image as the window, 12 of 12 outputs are training photos (RMSE at most 0.001) and every pixel leans on one photo. With a window of 23, 11 and 5 pixels, 0 of 12 are copies: the nearest training photo is 0.37, 0.40 and 0.42 away at the median (two training photos are 0.34 apart on the same measure), and a face draws on about 175, 700 and 2,200 photos. The outputs are rough collages, not good faces. This is a simplified form of the local score machine of Kamb and Ganguli (2024, arXiv 2412.20292): one window size for all times, and no translation equivariance. It illustrates one hypothesis for why a network does not copy; it is not a measurement on the DDPM, and the question is open.

**A sampler with the exact minimizer returns training photos; the network does not (real).** With $\hat x_0^\star$ in the network's place, 128 of 128 runs end on a training photo (64×64 RMSE at most 0.0012). The network's face is 0.36 from its nearest training photo at the median and never closer than 0.24; a training photo is 0.34 from its nearest other photo, and a random photo is 0.70 away. So the network's faces stand among the photos as one more photo would.

**The two samplers still agree on a region (real).** The photo that the exact minimizer returns is, at the median, the 220th nearest of 60,000 to the network's face from the same start (quartiles 34 and 1,152); in 85 of 128 runs it is in the nearest 1%.

**Where the two guesses part (real).** On 32×32 averages of the guesses from the same $x_t$: at $t=999$ the exact minimizer and the Gaussian denoiser are 0.03 apart, and the network is 0.46 from both (its $\hat\varepsilon$ error is multiplied by $\sigma_t/\alpha_t=157$). The network and the exact minimizer are closest at $t=859$ (0.24), where 31 photos are still in play. From $t=879$ on the network is closer to the Gaussian denoiser than to the minimizer of its own loss (0.24 against 0.25 at $t=879$; 0.15 against 0.27 at $t=779$). At low noise that comparison is no longer informative, because every reasonable denoiser returns nearly $x_t$; the 0.32 to 0.35 that remains between the network and the exact minimizer is the distance between a new face and the nearest photo.

**The same ω, other readers (real).** Agreement is the cosine between two readers' 64×64 outputs from the same $\varepsilon$, after each reader's mean image is removed; 128 outcomes; outputs of two different outcomes agree at −0.01 to 0.00. With the DDPM: NCSN++ (another architecture, VE process, same photos) 0.92; NCSN++ trained on FFHQ 0.90; the Gaussian denoiser 0.86; the DDPM trained on churches 0.73 (0.65 after the mean colour of every image is removed); the exact minimizer 0.58. The partner from the same start is the most similar of all 128 outputs in 128, 128, 128, 126 and 72 outcomes. On the detail that 8×8 block averages leave out, the same five readers agree with the DDPM at 0.86, 0.79, 0.72, 0.51 and 0.28. So most of what $\omega$ means to the DDPM is shared by a linear filter and much of it by a model that never saw a face; the two networks agree with each other beyond the linear filter; and the reader that agrees least with the DDPM is the exact minimizer of its own loss, which can answer only with one of 60,000 photos.

**Which hypothesis breaks (real).** Mean brightness of a face, its spread over faces, and the mean of the green channel, with one bootstrap standard error. Training photos: $-0.143$, 0.244, $-0.175$. Standard start, 100 steps: $\eta=0$ gives $-0.052\pm0.015$, $0.249\pm0.010$, $+0.083\pm0.017$; $\eta=1$ gives $-0.092\pm0.018$, $0.296\pm0.012$, $-0.004\pm0.020$. True $p_T$ start: $\eta=0$ gives $-0.142\pm0.018$, $0.285\pm0.012$, $-0.021\pm0.020$; $\eta=1$ gives $-0.163\pm0.019$, $0.305\pm0.013$, $-0.081\pm0.021$. So the start explains the mean brightness (32% of the variance of a photo's mean brightness survives in $x_T$), but not the green cast, and with the right start the spread is too wide for both samplers. On the same 64 outcomes the ODE with 100 and with 1,000 steps agrees (mean 0.002 and 0.003, spread 0.217 and 0.216), so the step size explains nothing measurable. What is left is the learned score, and it moves the law differently for $\eta=0$ and $\eta=1$: in all three pairs the $\eta=1$ run is closer to the photos in colour.

**The exact sheet of a training set is a staircase (toy).** With 8 training points in place of the density, every ODE outcome ends within 0.06 of a training point, about 20 outcomes on each; $\eta=1$ ends on the same points.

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

- The exact minimizer uses a Hub copy of CelebA-HQ at 256×256. Its resizing can differ from the copy that the model was trained on; this matters only at low noise, long after the collapse.
- Part one uses 128 outcomes and one sampler ($\eta=0$, 100 steps). The exact minimizer is evaluated on the network's trajectory, not on draws of $p_t$.
- "Does not copy" is measured as pixel RMSE at 64×64 to the nearest of 60,000 candidates, not with a perceptual or identity metric.
- The VE readers need a scale correction of the noise estimate at high $\sigma$ (Section 3). Without it the outputs are the same faces with residual noise.
- The start test has 256 outcomes (64 for 1,000 steps); the differences that the text names are larger than two standard errors, the others are not claimed.
- The training photos are shown as 128-pixel tiles, as in the papers that use this dataset.
- One axis cannot show all of $\Omega$. The page orders outcomes by one coordinate (the start quantile in the toy, the angle $\theta$ for the faces); the kicks sit "behind" each point.
- The real sheet's height is a one-dimensional summary of a 196,608-dimensional state: the projection of the model's guess, at 32×32 pixels, onto the line from face A to face B.
- Distances between faces are pixel RMSE at 64×64, not a perceptual metric.
- The real model's numbers come from one 100-step grid in fp16; the toy's are exact up to the step size.

## 6. References

- Lecture 1, slide 20; Lecture 2, slide 41; Lecture 3, Score SDE Framework: slides 23, 61, 62, 70, 71, 83, 84. Lecture 9, Learning Fast Generators from Scratch, p. 12. Midterm 1, Problem 4.
- B. D. O. Anderson (1982). Reverse-time diffusion equation models. *Stochastic Processes and their Applications* 12(3), 313–326.
- J. Ho, A. Jain, P. Abbeel (2020). Denoising diffusion probabilistic models. NeurIPS.
- J. Song, C. Meng, S. Ermon (2021). Denoising diffusion implicit models. ICLR.
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole (2021). Score-based generative modeling through stochastic differential equations. ICLR.
- T. Karras, M. Aittala, T. Aila, S. Laine (2022). Elucidating the design space of diffusion-based generative models. NeurIPS. arXiv:2206.00364.
- G. Biroli, T. Bonnaire, V. de Bortoli, M. Mézard (2024). Dynamical regimes of diffusion models. *Nature Communications* 15, 9957. arXiv:2402.18491.
- M. Kamb, S. Ganguli (2024). An analytic theory of creativity in convolutional diffusion models. arXiv:2412.20292.
- M. Niedoba, B. Zwartsenberg, K. Murphy, F. Wood (2024). Towards a mechanistic explanation of diffusion model generalization. arXiv:2411.19339.
- H. Zhang, J. Zhou, Y. Lu, M. Guo, P. Wang, L. Shen, Q. Qu (2023). The emergence of reproducibility and generalizability in diffusion models. arXiv:2310.05264.
- B. Wang, J. J. Vastola (2023). The hidden linear structure in score-based models and its application. arXiv:2311.10892.
- three.js r128 and KaTeX 0.16.9, loaded from cdnjs.
