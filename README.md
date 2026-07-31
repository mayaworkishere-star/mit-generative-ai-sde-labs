
# Generative AI with Stochastic Differential Equations  
### Personal Learning Labs — MIT 6.S184

This repository documents my hands-on learning journey through **MIT 6.S184: Generative AI with Stochastic Differential Equations**.

The course introduces the mathematical foundations behind diffusion models, score-based generative modeling, and flow matching. My focus in these notebooks is not only completing the exercises, but also adding personal notes, experiments, visualizations, and quantitative validation.

## What I Learned

Generative models do not simply “draw” an image in one step. They learn how to transform a simple random distribution, such as Gaussian noise, into a complex data distribution.

```text
Random noise
    ↓
Learned vector field / score field
    ↓
Structured samples resembling the target data
```

## Lab 1 — ODEs, SDEs, and Langevin Dynamics

In the first lab, I implemented and explored:

- Euler simulation for ordinary differential equations (ODEs)
- Euler-Maruyama simulation for stochastic differential equations (SDEs)
- Brownian motion
- Ornstein-Uhlenbeck processes
- Gaussian mixture distributions and score functions
- Langevin dynamics for transforming a simple source distribution into a multi-modal target distribution

Key takeaway:

> An SDE combines a deterministic direction of motion with random noise. Langevin dynamics uses the score of a distribution to guide random samples toward high-probability regions.

## Lab 2 — Flow Matching and Score Matching

In the second lab, I implemented:

- Gaussian conditional probability paths
- Conditional vector fields
- Conditional scores
- Conditional Flow Matching training
- Conditional Score Matching training
- Flow-derived score parameterization
- Linear probability paths between arbitrary source and target distributions

The learned flow model transforms samples from a simple source distribution into a five-mode target distribution.

### Quantitative Validation

I evaluated the learned flow using Maximum Mean Discrepancy (MMD²) and mode coverage.

| Metric | Result |
|---|---:|
| MMD² — learned model vs. target | -0.000419 |
| MMD² — target vs. target baseline | -0.000655 |
| Mode coverage | 5 / 5 modes |
| Generated mode proportions | `[0.201, 0.198, 0.216, 0.179, 0.206]` |

The slightly negative MMD² values are expected from an unbiased finite-sample estimator and should be interpreted as approximately zero. The learned model closely matches the target-sampling baseline and covers all modes without mode collapse.

## Main Insights

- **ODEs** create deterministic sample trajectories.
- **SDEs** add stochasticity while preserving the intended probability distribution.
- **Flow Matching** learns a vector field that transports one distribution into another.
- **Score Matching** learns directions toward high-probability regions.
- A learned flow can, under Gaussian probability paths, also be used to derive a score field.
- Flow Matching can work between arbitrary sampleable distributions; the source does not have to be Gaussian.

## Repository Structure

```text
.
├── lab_01_odes_sdes.ipynb
├── lab_02_flow_and_score_matching.ipynb
├── README.md
├── requirements.txt
└── images/
```

## Setup

```bash
pip install torch torchvision numpy matplotlib seaborn tqdm celluloid
```

Open and run the notebooks in VS Code or Google Colab.

## Visual Results

Suggested visualizations to add in the `images/` folder:

- Langevin dynamics transforming random samples into a Gaussian mixture
- Ground-truth versus learned marginal probability paths
- Learned ODE trajectories
- Learned SDE trajectories
- Score-field comparison
- Linear flow from circles to a checkerboard distribution

## Attribution

This repository is a personal learning adaptation of the labs from:

- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/2026/)

The original course materials and lab structure belong to the MIT 6.S184 course authors. My additions include completed implementations, personal explanations, experiments, validation, and visualizations.

Please refer to the official course materials for their license terms. This repository is shared for educational and non-commercial learning purposes.

## Next Steps

- Complete Lab 3 on image generation, VAEs, and DiT-based models
- Build a small MNIST flow-matching or diffusion mini-project
- Compare deterministic ODE sampling with stochastic SDE sampling
- Explore conditioning and classifier-free guidance
