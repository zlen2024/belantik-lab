# Draft message to Extropic research team

**Subject** · Word2Energy research access to Z1

Hi Extropic team,

I'm developing Word2Energy, a research project that represents 150,000 English words as Ising energy landscapes. The [public inference package on Hugging Face](https://huggingface.co/nel020513/word2energy-v1) includes weights, vocabulary, a THRML CPU CLI and a 14-p-bit reference test. After setup, you can run `python run_fixture_thrml.py` to reproduce the simulator check.

We have run inference in the THRML simulator. Our full paired-word graph has 298 p-bits, 380 symmetric couplings and a maximum active degree of six. We'd like to test a smaller 14-p-bit program on physical Z1 hardware and compare its output against exact enumeration.

Is there a research access programme for this kind of test? I'd also appreciate guidance on the accepted program format, supported bias and coupling ranges, and whether unused couplings can be set to zero.

Thank you!
