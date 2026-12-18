# Draft message to Extropic research team

**Subject: Word2Energy — testing a sparse learned Ising embedding on Z1**

Hi Extropic team,

I'm developing Word2Energy, a research project that learns word embeddings as Ising energy functions from unlabeled text using a skip-gram-style contrastive objective. The current checkpoint contains an English vocabulary of 150,000 words. Each word has 128 visible p-bits and 21 latent selector p-bits, with learned bias and coupling parameters.

A paired-word program has 298 p-bits, 380 symmetric Ising couplings, maximum active degree six, and a two-colour Gibbs schedule. We have checked an embedding on the published ideal Z1 offset graph and tested a sampled-gradient training pilot using THRML. The current inference and optimizer also use classical host computations.

I'd like to make the embedding weights available on Hugging Face as a research artifact and test a small known-answer program on a real Z1, if research access is possible.

Could you advise on these questions?

1. What is the preferred model or program interchange format for Z1 research? Would you accept explicit bias arrays, symmetric coupling arrays, sparse edges and grid coordinates, or do you recommend a THRML/Torx/Thermalizers export, Equinox checkpoint or another schema?
2. Can the backend program arbitrary signed symmetric Ising couplings and per-p-bit biases within the Z1 graph? What are the allowed ranges, quantization levels and temperature conventions, and can unused neighbouring couplings be disabled?
3. Is it possible to repeatedly load two words' learned parameters into a fixed graph, execute two-colour Gibbs sampling, and read out selector/leaf spins or sufficient statistics? What are the expected programming and readout limitations?
4. Is there a public simulator/compiler or early research access process for checking the graph and running a small exact-enumeration fixture on physical Z1? I would also be interested in research grants or collaboration.

I can provide a minimal 14-p-bit paired-selector fixture, a 298-p-bit full-pair graph, test statistics from THRML, and a portable model checkpoint.

Thank you!
