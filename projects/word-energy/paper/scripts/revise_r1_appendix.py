"""Round-1 edits to sections/A_appendix.tex and 11_statements.tex (idempotent)."""
import pathlib

SEC = pathlib.Path(__file__).resolve().parents[1] / 'sections'
P = SEC / 'A_appendix.tex'
s = P.read_text(encoding='utf-8')

R = [
    ('1 Dec & \\commit{fa4d744} & P46 & S & \\emph{in progress} \\\\',
     '1 Dec & \\commit{736b427} & P46 & S & \\verdict{p46_reduce_M3} \\\\\n1 Dec & \\commit{58673a6} & P47 & S & \\emph{in progress} (code \\commit{8db7352}) \\\\'),
    ('\\item \\texttt{G3Linear.lean}: unbiasedness of the linear gradient estimator given unbiased posteriors.',
     '\\item \\texttt{G3Linear.lean}: algebraic identities expressing the gradient error as a linear function of the posterior errors (not a proof of unbiasedness or mixing).'),
    ('\\item \\texttt{Z1GptCritic.lean}: auxiliary marginal $\\sum_t e^{axt+\\sgn(J)aty}=2e^{|J|}e^{Jxy}$ under $\\cosh 2a=e^{2|J|}$ (Proposition~\\ref{prop:gadget}).',
     '\\item \\texttt{Z1GptCritic.lean}: auxiliary marginal $\\sum_t e^{axt+\\sgn(J)aty}=2e^{|J|}e^{Jxy}$ assuming $\\cosh 2a=e^{2|J|}$ (Proposition~\\ref{prop:gadget}); the $\\arcosh$ existence step is not formalised.'),
    ('\\caption{Remote CPU cost computed from container seconds (not invoices). The project applies a conservative $3\\times$ factor against a USD~10 cumulative cap (guard USD~9.50). Remote runs before G2 are not included (\\tbd).}',
     '\\caption{Remote CPU cost from G2 to P47, computed from container seconds (not invoices) with a conservative $3\\times$ factor. The cumulative cap was USD~5 (guard USD~4.75) through P44 and was raised to USD~10 (guard USD~9.50) on 1 December 2026, after P44. Remote runs before G2 (sampler studies P16--P34) predate this accounting and are not itemised here; their recorded estimates are small (e.g.\\ P24 $<$ USD~0.05).}'),
    ('P38 & \\tbd & 0.067 & 2.07 \\\\',
     'P38 & --- & 0.067 & 2.07 \\\\'),
    ('P39, P41--P43, P45, P46 & 0 (local) & 0 & 2.07 \\\\',
     'P39, P41--P43 & 0 (local) & 0 & 2.07 \\\\'),
    ('P44 & 0.32 & 0.95 & 4.43 \\\\',
     'P44 & 0.32 & 0.95 & 4.43 \\\\\nP45--P47 & 0 (local) & 0 & 4.43 \\\\'),
]
for old, new in R:
    if new in s:
        continue
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)

METRICS = r"""
\section{Metric Definitions and Sampler Schedule}\label{app:metrics}

\paragraph{Sense separation (AUC$_\text{bal}$).}
For each occurrence of a pseudoword target, the model's sense read-out is the posterior $r_S(\cdot)$ over its window's cues.
For a pair of occurrences, the similarity is $1-\mathrm{TV}$ between their posteriors.
The AUC measures how well similarity separates same-origin from different-origin pairs; the ``bal'' variant balances the two same-origin types.
Targets are macro-averaged, within the 50:50 stratum.
Null distributions use 200 within-target permutations, and confidence intervals use bootstrap over targets.
Exact pairing rules are frozen in amendments P8--P10 and P30.

\paragraph{Posterior estimates and $z$.}
Each posterior is estimated from $C$ chains (each a full PT ensemble), giving read-out traces $x_{c,t}\in\{0,1\}$ of $h=+1$ at the cold rung, $t=1..n$. Then:
\begin{itemize}
  \item $\hat r=\bar x$ (the mean of the chain means $m_c$);
  \item $\widehat{\mathrm{SE}}=\mathrm{sd}(m_c)/\sqrt C$, the between-chain standard error;
  \item $z=(\hat r-r)/\widehat{\mathrm{SE}}$, where $r$ is the exact posterior. $z$ is undefined (fail-closed) if $\widehat{\mathrm{SE}}$ is zero or non-finite.
\end{itemize}

\paragraph{Mixing diagnostics.}
\begin{itemize}
  \item Split-$\widehat R$ \citep{gelman1992inference}, computed on half-chains.
  \item $\mathrm{ESS}=C\,\widehat{\mathrm{Var}}(x)/\widehat{\mathrm{Var}}(m_c)$: a batch-means estimator with chains as batches, capped at $Cn$.
  \item $\tau=Cn/\mathrm{ESS}$, in segments.
\end{itemize}
A posterior is \emph{converged} if it is non-degenerate, $z$ is finite, $\widehat R\le1.05$ and $\mathrm{ESS}\ge400$.
Thresholds on $|z|$ are Bonferroni-corrected per amendment at family-wise $\alpha=0.01$, two-sided. For example, $4.53$ for 1{,}728 posteriors (P40) and $4.45$ for 1{,}152 (P44).

\paragraph{Gradient audit.}
At each audited step, $\hat g$ and $g$ are projected on six unit directions: $g/\|g\|$ and five fixed random directions.
$z_d$ is the projected difference divided by its estimated standard error.
The cosine $\cos(\hat g,g)$ is recorded when $\|g\|\ge10^{-3}$.

\paragraph{Trajectory fidelity.}
This compares three trajectories started from the same checkpoint and minibatches:
\begin{itemize}
  \item the exact trajectory $\theta^{\text{ex}}$, using exact posteriors;
  \item the hybrid trajectory $\theta^{\text{hyb}}$, using sampled posteriors;
  \item $K=10$ replicate trajectories $\theta^{\text{iid},k}$, using means of $M=1{,}000$ independent exact posterior samples.
\end{itemize}
The test passes if $\|\theta^{\text{hyb}}_T-\theta^{\text{ex}}_T\|_2\le3\,\mathrm{median}_k\|\theta^{\text{iid},k}_T-\theta^{\text{ex}}_T\|_2$ for every seed.

\begin{table}[h]
\centering
\caption{Sampler schedule.}
\label{tab:schedule}
\begin{tabular}{@{}ll@{}}
\toprule
Item & Setting \\
\midrule
Coupling ladder & $s\in\{1,0.7,0.5,0.35,0.25\}$, $\bm\kappa\leftarrow s\bm\kappa$, $\phi_w$ recomputed per rung \\
Segment & 2 block-Gibbs sweeps per replica, then even--odd neighbour swaps \\
Chains per posterior & $C=32$ \\
Warm-up / sampling (R5b--R5g, Z1G-PT) & 500 / 2{,}000 segments \\
Warm-up / sampling (P40, P43, P44) & 200 / 1{,}000 segments \\
Cluster flip (P43--P46) & after each Gibbs segment, one proposal per cue \\
Initialisation & independent spins from field marginals $\sigma(b)$ \\
Optimiser & Adam, learning rate $10^{-2}$, global-norm clip 5, $B=16$ (P38--P44) \\
\bottomrule
\end{tabular}
\end{table}
"""
anchor = '\\section{Remote Compute Cost}\\label{app:cost}'
if 'app:metrics' not in s:
    assert s.count(anchor) == 1
    s = s.replace(anchor, METRICS.strip() + '\n\n' + anchor)
P.write_text(s, encoding='utf-8', newline='')

Q = SEC / '11_statements.tex'
t = Q.read_text(encoding='utf-8')
t = t.replace('Remote CPU compute cost about USD~4.43 (G2--P44, conservative $3\\times$ rate); no paid hardware or vendor simulator was used.',
              'Remote CPU compute from G2 to P47 cost about USD~4.43 at a conservative $3\\times$ rate (\\Cref{app:cost}); no physical hardware or vendor simulator was used.')
Q.write_text(t, encoding='utf-8', newline='')
print('ok')
