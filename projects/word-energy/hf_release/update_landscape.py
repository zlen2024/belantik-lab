"""One-time edit of the package: add the energy landscape to w2e.py and the model card."""
from pathlib import Path
O = Path(__file__).resolve().parent / "word2energy"
def edit(n, pairs):
    s = (O / n).read_text(encoding="utf8")
    for a, b in pairs: assert s.count(a) == 1, (n, s.count(a), a); s = s.replace(a, b)
    (O / n).write_text(s, encoding="utf8", newline="\n")
edit("w2e.py", [
('python w2e.py verify ', 'python w2e.py landscape music        deepest valleys in the energy landscape of one word\npython w2e.py verify '),
('    def sample(self, word, context, chains', '''    def _log_partition(self, u):
        """log sum_y exp(K sum_b y_b y_b+1) prod_b exp(u_b)^[y_b = +1], over the open chain of hubs."""
        K, a, b = self.cfg["K"], np.zeros(u.shape[:-1]), u[..., 0]
        for i in range(1, u.shape[-1]): a, b = np.logaddexp(a + K, b - K), np.logaddexp(a - K, b + K) + u[..., i]
        return np.logaddexp(a, b)

    def _landscape(self, word, x):
        u = np.log1p(np.tanh(self.cfg["J"]) * np.tanh(self.h[self.id(word)]) * x)
        u = u.reshape(*u.shape[:-1], -1, 3).sum(-1) + self.cfg["offset"]
        return self._log_partition(np.full(u.shape[-1], self.cfg["offset"])) - self._log_partition(u)

    def energy(self, word, t):
        """The energy embedding: E_word(t) for context spins t in {-1,+1}, shape (..., 48).
        Uses only the 48 word fields and the fixed graph. 0 is the level where random patterns have average weight."""
        t = np.asarray(t, float); assert t.shape[-1] == 48 and np.all(np.abs(t) == 1), "t must hold 48 values of -1 or +1"
        return self._landscape(word, t)

    def ground_state(self, word):
        """The pattern of lowest energy: every spin follows the sign of its word field."""
        return np.where(self.h[self.id(word)] < 0, -1, 1)

    def landscape(self, word):
        """Energy of all 5,000 words inside the landscape of `word`: -log mean exp(-E_word(t)), t drawn from each word's context fields.
        Low means the model expects the two words near each other in text, not that they are synonyms."""
        return self._landscape(word, np.tanh(self.g))

    def sample(self, word, context, chains'''),
('"sample", "verify"))', '"sample", "landscape", "verify"))'), ('dict(nearest=1, verify=0)', 'dict(nearest=1, landscape=1, verify=0)'),
('        elif z.command == "compare"', '        elif z.command == "landscape": e = m.landscape(*z.words); [print(f"{e[i]:+.3f}  {m.words[i]}") for i in np.argsort(e)[:10]]\n        elif z.command == "compare"')])
edit("README.md", [
('python w2e.py sample music song\n```', 'python w2e.py sample music song\npython w2e.py landscape music\n```'),
('m.sample("music", "song")     # the same, per hub, from spin samples\n', 'm.sample("music", "song")     # the same, per hub, from spin samples\nm.energy("music", t)          # energy of 48 context spins t (-1 or +1)\nm.landscape("music")          # energy of all 5,000 words in the landscape of "music"\n'),
('## Results\n', '''## Energy landscape of a word

Training is a quiz about pairs, as in skip-gram. After training the quiz and the context table can be set aside. What is left for each word is 48 word fields, and together with the fixed graph they define an energy for every pattern of 48 context spins:

`E_word(t) = -log Σ_y exp(K Σ_b y_b y_(b+1)) Π_b [e^f Π_(i in b) (1 + tanh J · tanh h_i · t_i)]^[y_b = +1] + constant`

`energy` gives this value. `landscape` places the other words in it: the energy of word v is `-log mean exp(-E_word(t))`, with t drawn from the context fields of v. This is the evidence that training used for the pair, up to a constant.

- A deep valley means **expected nearby in text**, not a synonym. The deepest valleys of `river` include `highway` and `road`.
- Some landscapes are shallow. For `car` the model learned little.
- `nearest` and `compare` do not use this energy. They use ordinary vectors, `h + g`, because that is the reading that was evaluated. The landscape itself has not been evaluated as a similarity measure for this model.

[`energy_landscape.html`](energy_landscape.html) is an interactive view of any two words, in Malay. Download it and open it in a browser; it works offline. The marked points are model energies, and the surface between them is smoothed for illustration.

## Results
'''),
('| `w2e.py` | loader and command line |', '| `w2e.py` | loader and command line |\n| `energy_landscape.html` | interactive landscapes of two words (Malay, offline) |')])
