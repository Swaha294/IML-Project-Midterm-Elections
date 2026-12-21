# IML-Project-Midterm-Elections
---
author:
  - name: [Swaha Bhattacharya](@Swaha294)
    affiliation: Yale University
  - name: [Neha Maniar](@nehamaniar-source)
    affiliation: Yale University
  - name: [Felicia Roman](@felicia9820)
    affiliation: Yale University
---

## Problem Statement
The goal of this project is to investigate whether a graph-based model can improve election prediction by capturing political similarities across congressional districts and states. For each of the 470 House and Senate races on the ballot November 3, 2026, the model will predict the winning candidate and the Democratic share of the two-party vote (with independent candidates included in the Democratic share). We are also aiming to quantify the uncertainty around these predictions and examine whether the learned graph representation shows meaningful insights into geographic and demographic political patterns.

## Data
The data contains multiple election and polling statistics across races, candidates, and congressional districts, both for the current midterm elections and for historical races. Data includes information on FEC money, election results, district PVI, and demographics. Specific details on the data are listed in the appendix of the full project description in `writeup/project_writeup.pdf`.

## Methods and Approach
### Multi-layer Perceptron Regression

**Training.** We model the Democratic share of the two-party vote in House race $i$ and election year $t$ as

$$
y_{it} = \sigma \Bigl(W_2 \tanh (W_1 X_{it} + b_1) + b_2 \Bigr)
$$

where each $X_{it}$ represents information about the $i^{th}$ congressional district in year $t$, including $\text{PVI}_{it}$, incumbency status (+1 for a Democratic incumbent, -1 for a Republican incumbent, and 0 for an open seat), and the log ratio of Democratic to Republican FEC receipts. We also include demographic characteristics of each congressional district when modeling House results.

Given the relatively small size of our training dataset (fewer than 2,000 observations), we use a relatively small batch size of 8 and experiment with different learning rates, selecting the configuration that minimizes mean absolute error (MAE) on the validation set. To constrain predictions to the interval (0, 1), we apply a sigmoid activation function after the final linear layer. Finally, we train the model using multiple random seeds to assess the robustness of its performance to different initializations. We implement the MLP in Python using PyTorch. Results were also compared to an XGBoost regression model trained using the same data.

Note that two methods were tested for validation: using a single year (2024 results) vs using each of 2014, 2018, and 2022 as validation sets while training on the remaining years. Having derived similar hyperparameters and MAE ($\approx 5\%$) on the 2026 results, we chose a single year (2024) as the validation data to follow a temporal split design.

**Prediction.** After selecting the learning rate that minimizes validation MAE, we train five instances of the MLP using different random seeds, keeping the remaining hyperparameters fixed. For each 2026 House race, we obtain an ensemble prediction by averaging the Democratic vote-share predictions across the five models. This yields an MAE of 5.3% on the 2026 midterm House election results. To quantify prediction uncertainty, we calibrate prediction intervals using the absolute residuals on the 2024 validation set.

The resulting output gives us a predicted mean for the Democratic share of the vote in each race and a 95% confidence interval.

### Graph Neural Network Regression

**Training.** We tested whether sharing information between politically similar races improves on a model that treats each race separately. Each of the 485 races is a node: 435 House districts and 50 state nodes for the Senate races. To estimate the graph we treated the races as variables. Each sample is one standardized demographic attribute or PVI in one year from 2018 to 2026, giving 60 samples for 485 nodes. No vote outcomes were used. We estimated edges with the parallel LASSO (AND and OR rules, $\lambda$ chosen by cross-validation) and the graphical LASSO. Because $p \gg n$ made cross-validation and EBIC unusable for the graphical LASSO, we chose its penalty to match the AND graph's density of about 9 neighbours per node, so the comparison isolates *which* edges each method selects. Over 80% of LASSO edges join races in different states, and community detection recovers familiar coalitions, such as Hispanic Sun Belt districts, college-educated suburbs and the white non-college heartland.

The GNN has two GraphSAGE-style layers that combine a node's own features with the mean of its neighbours'. Our comparison model is the same network with the neighbour term removed, so any difference comes from the graph. Each model was trained with 10 seeds, and models were compared with a paired bootstrap over races.

**Prediction.** In the initial backtest (train 2012–2020, test 2024), the GNN with the OR graph cut RMSE from 5.73 to 5.02 points ($p < 0.001$). The graphical LASSO also beats the AND graph at equal density.

### Gaussian Process Regression

**Training.** We model the Democratic share of the two-party vote in race $i$ and election year $t$ as

$$
y_{it} = N_t + \mathrm{PVI}_i + m_0 + f(x_i) + \eta_t + \varepsilon_{it}
$$

where $N_t$ is the national Democratic vote and $\mathrm{PVI}_i$ is the race's partisan lean. The first two terms give us an estimated baseline for each race and the Gaussian process models the remaining residual $r_{it} = y_{it} - N_t - \mathrm{PVI}_i$. The residual is the sum of $m_0$ (mean training residual) and $f \sim \mathcal{GP}(0, k)$, a function of six race-specific features: PVI, incumbency ($+1$ Democratic incumbent, $-1$ Republican, $0$ open seat), seniority of candidate (log of terms served), a first-term indicator, the log ratio of Democratic to Republican campaign receipts, and a Senate indicator. For House races we use a variant that adds six district demographic variables.

We construct a Gaussian kernel which includes a separate bandwidth $\ell_d$ for each feature

$$
k(r_i, r_j) = \sigma_f^2 \exp\!\Big(-\tfrac12 \sum_{d=1}^{6} \frac{(r_{id} - r_{jd})^2}{\ell_d^2}\Big) + \sigma_{yr}^2\,[t_i = t_j] + \sigma_{o}^2\,[i = j]
$$

We also add $\eta_t \sim \mathcal{N}(0, \sigma_{yr}^2)$, a shared error by every race in year $t$, and $\varepsilon_{it} \sim \mathcal{N}(0, \sigma_{o}^2)$, independent noise for each race with a separate variance by office (House or Senate). All 10 hyperparameters $\theta = (\sigma_f, \ell_1, \dots, \ell_6, \sigma_{yr}, \sigma_{\text{House}}, \sigma_{\text{Senate}})$ are fitted on the 2,957 contested races from 2012–2024 by maximizing the log marginal likelihood. We implemented the GP from scratch in NumPy and checked it against scikit-learn.

**Prediction.** Let $K$ be the matrix of the first two terms in the covariance between races, and $\Sigma_n$ the diagonal matrix of their noise variances $\sigma_o^2$. Let $K_*$ and $K_{**}$ be the same matrix evaluated between training and 2026 races and between 2026 races. Conditioning on the training residuals gives a Gaussian posterior for $m_0 + f + \eta$ with posterior mean and covariance

$$
\mu_* = m_0 + K_*^\top (K + \Sigma_n)^{-1} (r - m_0), \qquad
\Sigma_* = K_{**} - K_*^\top (K + \Sigma_n)^{-1} K_*.
$$

The forecast for all 2026 races is then the joint Gaussian

$$
y_* \sim \mathcal{N}\big(\hat N_{2026} + \mathrm{PVI}_* + \mu_*,\;\; \Sigma_* + \sigma_N^2 \mathbf{1}\mathbf{1}^\top + \sigma_o^2 I\big),
$$

The national vote $N_{2026}$ is not known before the election, so we estimate it from the generic-ballot polling average minus the average historical polling miss ($\hat N_{2026} = 52.9$) and we add the variance of those past misses ($\sigma_N^2 = 1.4^2$) to the covariance. The variance therefore has three sources: $\Sigma_*$ is the GP's uncertainty after fitting on the training data, $\sigma_N^2$ is the uncertainty in the national vote, and $\sigma_o^2$ is the race noise, fitted on the training data.

The resulting output gives us a predicted mean for the Democratic share of the vote in each race, a 95% confidence interval and a win probability $P(y_* > 50)$.