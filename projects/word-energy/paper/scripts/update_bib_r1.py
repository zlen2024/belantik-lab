"""Apply round-1 bibliography corrections and additions to paper/references.bib (idempotent).

Sources: web searches on 2026-12-01 (URLs in the provenance comments) and the
round-1 reviewer's web-checked metadata (paper/reviews/REVIEW_R1.md).
"""
import pathlib
import re

BIB = pathlib.Path(__file__).resolve().parents[1] / 'references.bib'
s = BIB.read_text(encoding='utf-8')

# --- add pages / fix fields of existing entries: key -> {field: value}
FIELDS = {
    'press2017using': {'pages': '157--163', 'volume': '2', 'address': 'Valencia, Spain'},
    'arora2018linear': {'pages': '483--495'},
    'neelakantan2014efficient': {'pages': '1059--1069'},
    'bartunov2016breaking': {'pages': '130--138', 'series': 'Proceedings of Machine Learning Research', 'volume': '51'},
    'athiwaratkun2017multimodal': {'pages': '1645--1656'},
    'bowman2016generating': {'pages': '10--21'},
    'li2015multisense': {'pages': '1722--1732'},
    'mikolov2013distributed': {'pages': '3111--3119'},
    'lecun2006tutorial': {'editor': 'Bak{\\i}r, G{\\"o}khan and Hofmann, Thomas and Sch{\\"o}lkopf, Bernhard and Smola, Alexander J. and Taskar, Ben and Vishwanathan, S. V. N.'},
}
for key, fields in FIELDS.items():
    m = re.search(r'(@\w+\{' + re.escape(key) + r',\n)(.*?)(\n\})', s, flags=re.S)
    assert m, key
    body = m.group(2)
    for f, v in fields.items():
        if re.search(r'^\s*' + f + r'\s*=', body, flags=re.M):
            continue
        body += ',\n  ' + f.ljust(9) + ' = {' + v + '}'
    s = s[:m.start(2)] + body + s[m.end(2):]

# --- full author lists (reviewer R1, arXiv abstract pages)
s = s.replace('author  = {Amico, M. and others},',
              'author  = {Amico, Mirko and Jelin{\\v{c}}i{\\v{c}}, Andra{\\v{z}} and Nancarrow, Colin Oscar and Tyrpak, Leo and Roberts, David and Morton, Seth and Sakthivadivel, Dalton and Gopal, Ashwin and Verdon, Guillaume},')
s = s.replace('author  = {Verdon, Guillaume and Tyrpak, D. and Lockwood, Owen and others},',
              'author  = {Verdon, Guillaume and Tyrpak, Leo and Lockwood, Owen and Morton, Seth and Neagoe, Alexander and Sugolov, Anton and MacCormack, Ian and Amico, Mirko},')
s = s.replace("""@article{kidger2021equinox,
  author  = {Kidger, Patrick and Garcia, Cristian},
  title   = {{E}quinox: Neural Networks in {JAX} via Callable {P}y{T}rees and Filtered Transformations},
  journal = {Differentiable Programming Workshop at NeurIPS 2021},""",
              """@inproceedings{kidger2021equinox,
  author  = {Kidger, Patrick and Garcia, Cristian},
  title   = {{E}quinox: Neural Networks in {JAX} via Callable {P}y{T}rees and Filtered Transformations},
  booktitle = {Differentiable Programming Workshop at Neural Information Processing Systems},""")
s = s.replace("% [JOURNAL-ID] npj Unconventional Computing; doi from REFERENCES.md; arXiv:2510.23972v2\n@article{jelincic2026efficient,",
              "% [JOURNAL-ID] npj Unconventional Computing; doi from REFERENCES.md; arXiv:2510.23972v2 (volume/article no. TBD)\n@article{jelincic2026efficient,")

NEW = r"""
% ---------------- R1 additions (all [WEB], verified 2026-12-01) ----------------

% [WEB] https://arxiv.org/abs/2110.02481 ; Nat. Electron. 5(7):460-468
@article{aadit2022massively,
  author  = {Aadit, Navid Anjum and Grimaldi, Andrea and Carpentieri, Mario and Theogarajan, Luke and Martinis, John M. and Finocchio, Giovanni and Camsari, Kerem Y.},
  title   = {Massively Parallel Probabilistic Computing with Sparse {I}sing Machines},
  journal = {Nature Electronics},
  volume  = {5},
  number  = {7},
  pages   = {460--468},
  year    = {2022},
  doi     = {10.1038/s41928-022-00774-2}
}

% [WEB] https://arxiv.org/abs/2303.10728 ; doi 10.1038/s41928-024-01182-4
@article{niazi2024training,
  author  = {Niazi, Shaila and Aadit, Navid Anjum and Mohseni, Masoud and Chowdhury, Shuvro and Qin, Yao and Camsari, Kerem Y.},
  title   = {Training Deep {B}oltzmann Networks with Sparse {I}sing Machines},
  journal = {Nature Electronics},
  year    = {2024},
  doi     = {10.1038/s41928-024-01182-4}
}

% [WEB] Phys. Rev. X 7, 031014 (2017)
@article{camsari2017stochastic,
  author  = {Camsari, Kerem Yunus and Faria, Rafatul and Sutton, Brian M. and Datta, Supriyo},
  title   = {Stochastic $p$-Bits for Invertible Logic},
  journal = {Physical Review X},
  volume  = {7},
  number  = {3},
  pages   = {031014},
  year    = {2017},
  doi     = {10.1103/PhysRevX.7.031014}
}

% [WEB] https://link.springer.com/doi/10.1007/s11128-008-0082-9
@article{choi2008minor,
  author  = {Choi, Vicky},
  title   = {Minor-Embedding in Adiabatic Quantum Computation: {I}. {T}he Parameter Setting Problem},
  journal = {Quantum Information Processing},
  volume  = {7},
  number  = {5},
  pages   = {193--209},
  year    = {2008},
  doi     = {10.1007/s11128-008-0082-9}
}

% [WEB] https://arxiv.org/abs/1406.2741
@article{cai2014practical,
  author  = {Cai, Jun and Macready, William G. and Roy, Aidan},
  title   = {A Practical Heuristic for Finding Graph Minors},
  journal = {arXiv preprint arXiv:1406.2741},
  year    = {2014}
}

% [WEB] https://ojs.aaai.org/index.php/AAAI/article/view/8924 (pp. 1199-1205)
@inproceedings{dumoulin2014challenges,
  author    = {Dumoulin, Vincent and Goodfellow, Ian J. and Courville, Aaron and Bengio, Yoshua},
  title     = {On the Challenges of Physical Implementations of {RBM}s},
  booktitle = {Proceedings of the Twenty-Eighth AAAI Conference on Artificial Intelligence},
  pages     = {1199--1205},
  year      = {2014},
  doi       = {10.1609/aaai.v28i1.8924}
}

% [WEB] Phys. Rev. 113, 969-981 (1959)
@article{fisher1959transformations,
  author  = {Fisher, Michael E.},
  title   = {Transformations of {I}sing Models},
  journal = {Physical Review},
  volume  = {113},
  number  = {4},
  pages   = {969--981},
  year    = {1959},
  doi     = {10.1103/PhysRev.113.969}
}

% [WEB] J. Chem. Phys. 113, 6042 (2000)
@article{sugita2000multidimensional,
  author  = {Sugita, Yuji and Kitao, Akio and Okamoto, Yuko},
  title   = {Multidimensional Replica-Exchange Method for Free-Energy Calculations},
  journal = {The Journal of Chemical Physics},
  volume  = {113},
  number  = {15},
  pages   = {6042--6051},
  year    = {2000},
  doi     = {10.1063/1.1308516}
}

% [WEB] J. Chem. Phys. 116, 9058 (2002)
@article{fukunishi2002hamiltonian,
  author  = {Fukunishi, Hiroaki and Watanabe, Osamu and Takada, Shoji},
  title   = {On the {H}amiltonian Replica Exchange Method for Efficient Sampling of Biomolecular Systems: Application to Protein Structure Prediction},
  journal = {The Journal of Chemical Physics},
  volume  = {116},
  number  = {20},
  pages   = {9058--9067},
  year    = {2002},
  doi     = {10.1063/1.1472510}
}

% [WEB] https://proceedings.mlr.press/v15/gonzalez11a.html
@inproceedings{gonzalez2011parallel,
  author    = {Gonzalez, Joseph and Low, Yucheng and Gretton, Arthur and Guestrin, Carlos},
  title     = {Parallel {G}ibbs Sampling: From Colored Fields to Thin Junction Trees},
  booktitle = {Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {15},
  pages     = {324--332},
  year      = {2011}
}

% [WEB] JASA 99(467):799-804, doi 10.1198/016214504000001132
@article{geweke2004getting,
  author  = {Geweke, John},
  title   = {Getting It Right: Joint Distribution Tests of Posterior Simulators},
  journal = {Journal of the American Statistical Association},
  volume  = {99},
  number  = {467},
  pages   = {799--804},
  year    = {2004},
  doi     = {10.1198/016214504000001132}
}

% [WEB] https://arxiv.org/abs/1804.06788
@article{talts2018validating,
  author  = {Talts, Sean and Betancourt, Michael and Simpson, Daniel and Vehtari, Aki and Gelman, Andrew},
  title   = {Validating {B}ayesian Inference Algorithms with Simulation-Based Calibration},
  journal = {arXiv preprint arXiv:1804.06788},
  year    = {2018}
}

% [WEB] https://aclanthology.org/J14-4005/
@article{pilehvar2014large,
  author  = {Pilehvar, Mohammad Taher and Navigli, Roberto},
  title   = {A Large-Scale Pseudoword-Based Evaluation Framework for State-of-the-Art Word Sense Disambiguation},
  journal = {Computational Linguistics},
  volume  = {40},
  number  = {4},
  pages   = {837--881},
  year    = {2014},
  doi     = {10.1162/COLI_a_00202}
}

% [WEB] https://researchr.org/publication/Gaustad01 (ACL 2001 companion volume, pp. 61-66)
@inproceedings{gaustad2001statistical,
  author    = {Gaustad, Tanja},
  title     = {Statistical Corpus-Based Word Sense Disambiguation: Pseudowords vs.\ Real Ambiguous Words},
  booktitle = {Proceedings of the 39th Annual Meeting of the Association for Computational Linguistics (Companion Volume)},
  pages     = {61--66},
  year      = {2001}
}

% [WEB] https://aclanthology.org/N10-1013/
@inproceedings{reisinger2010multi,
  author    = {Reisinger, Joseph and Mooney, Raymond J.},
  title     = {Multi-Prototype Vector-Space Models of Word Meaning},
  booktitle = {Human Language Technologies: The 2010 Annual Conference of the North American Chapter of the Association for Computational Linguistics},
  pages     = {109--117},
  address   = {Los Angeles, California},
  year      = {2010}
}

% [WEB] JAIR 63:743-788, doi 10.1613/jair.1.11259
@article{camachocollados2018word,
  author  = {Camacho-Collados, Jose and Pilehvar, Mohammad Taher},
  title   = {From Word to Sense Embeddings: A Survey on Vector Representations of Meaning},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {63},
  pages   = {743--788},
  year    = {2018},
  doi     = {10.1613/jair.1.11259}
}

% [WEB] https://papers.nips.cc/paper/3856-replicated-softmax-an-undirected-topic-model
@inproceedings{hinton2009replicated,
  author    = {Hinton, Geoffrey E. and Salakhutdinov, Ruslan R.},
  title     = {Replicated Softmax: An Undirected Topic Model},
  booktitle = {Advances in Neural Information Processing Systems 22 (NIPS)},
  pages     = {1607--1614},
  year      = {2009}
}

% [WEB] Phys. Rev. Lett. 62, 361-364 (1989)
@article{wolff1989collective,
  author  = {Wolff, Ulli},
  title   = {Collective {M}onte {C}arlo Updating for Spin Systems},
  journal = {Physical Review Letters},
  volume  = {62},
  number  = {4},
  pages   = {361--364},
  year    = {1989},
  doi     = {10.1103/PhysRevLett.62.361}
}
"""
if 'aadit2022massively' not in s:
    s = s.rstrip('\n') + '\n' + NEW
BIB.write_text(s, encoding='utf-8', newline='')
print('ok')
