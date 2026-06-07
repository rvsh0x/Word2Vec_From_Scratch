"""
Word2Vec (Skip-gram + Negative Sampling) implémenté from scratch en NumPy.
Aucune bibliothèque d'embedding (gensim / torch / keras) n'est utilisée.
Gradients calculés manuellement, descente de gradient stochastique (SGD).
"""

import numpy as np
from collections import Counter
import random


class Word2Vec:
    def __init__(self, vocab_size=0, embedding_dim=50, learning_rate=0.05, n_negative=5):
        # vocab_size sera recalculé dans build_vocab à partir du corpus réel
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lr = learning_rate
        self.n_negative = n_negative          # nombre de négatifs par couple positif (5 à 10)

        self.word2idx = {}
        self.idx2word = {}
        self.word_counts = None
        self.neg_prob = None                  # distribution de bruit (unigram^0.75)

        # W_in  : vecteurs des mots "centraux"  (les embeddings finaux)
        # W_out : vecteurs des mots "contextes" (matrice de sortie)
        self.W_in = None
        self.W_out = None

    # ------------------------------------------------------------------ #
    #  Tokenisation
    # ------------------------------------------------------------------ #
    @staticmethod
    def tokenize(sentence):
        """Tokenisation simple : minuscules + découpage sur les espaces."""
        return sentence.lower().strip().split()

    # ------------------------------------------------------------------ #
    #  Construction du vocabulaire + initialisation des matrices
    # ------------------------------------------------------------------ #
    def build_vocab(self, corpus, min_count=1, seed=42):
        counter = Counter()
        for sentence in corpus:
            counter.update(self.tokenize(sentence))

        # On ne garde que les mots assez fréquents
        vocab = [w for w, c in counter.items() if c >= min_count]

        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.vocab_size = len(vocab)
        self.word_counts = np.array([counter[w] for w in vocab], dtype=np.float64)

        # Initialisation des embeddings
        #  - W_in : petite distribution uniforme centrée sur 0
        #  - W_out : zéros (convention courante de l'article original)
        rng = np.random.default_rng(seed)
        self.W_in = (rng.random((self.vocab_size, self.embedding_dim)) - 0.5) / self.embedding_dim
        self.W_out = np.zeros((self.vocab_size, self.embedding_dim))

        # Distribution de negative sampling : P(w) ∝ count(w)^0.75
        freq = self.word_counts ** 0.75
        self.neg_prob = freq / freq.sum()

        return self.word2idx

    # ------------------------------------------------------------------ #
    #  Génération des couples (target, context)
    # ------------------------------------------------------------------ #
    def generate_training_data(self, corpus, window_size=2):
        """Pour chaque mot central, on crée un couple avec chaque mot
        situé dans la fenêtre [-window_size, +window_size]."""
        data = []
        for sentence in corpus:
            tokens = [self.word2idx[w] for w in self.tokenize(sentence) if w in self.word2idx]
            for center_pos, center in enumerate(tokens):
                start = max(0, center_pos - window_size)
                end = min(len(tokens), center_pos + window_size + 1)
                for ctx_pos in range(start, end):
                    if ctx_pos == center_pos:
                        continue
                    data.append((center, tokens[ctx_pos]))
        return data

    # ------------------------------------------------------------------ #
    #  Fonction sigmoïde (stable numériquement)
    # ------------------------------------------------------------------ #
    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    # ------------------------------------------------------------------ #
    #  Tirage des exemples négatifs
    # ------------------------------------------------------------------ #
    def _sample_negatives(self, context_idx):
        negs = []
        while len(negs) < self.n_negative:
            cand = np.random.choice(self.vocab_size, p=self.neg_prob)
            if cand != context_idx:          # on évite de tirer le vrai contexte
                negs.append(cand)
        return np.array(negs, dtype=np.int64)

    # ------------------------------------------------------------------ #
    #  Entraînement (SGD avec gradients manuels)
    # ------------------------------------------------------------------ #
    def train(self, training_data, epochs=1000, verbose=True):
        """
        Pour chaque couple positif (target, context) :
            objectif = log σ(u_c · v_t) + Σ_neg log σ(-u_n · v_t)
        On minimise l'opposé de cet objectif. Le gradient pour chaque
        vecteur de sortie u_i vaut (σ(u_i·v_t) - label_i) ; label=1 pour
        le contexte réel, 0 pour les négatifs.
        """
        losses = []
        eps = 1e-10

        for epoch in range(epochs):
            random.shuffle(training_data)
            total_loss = 0.0

            for target, context in training_data:
                v = self.W_in[target]                      # (dim,) vecteur central

                negatives = self._sample_negatives(context)
                idxs = np.concatenate(([context], negatives))   # 1 positif + k négatifs
                labels = np.zeros(len(idxs))
                labels[0] = 1.0

                u = self.W_out[idxs]                        # (1+k, dim)
                scores = self.sigmoid(u @ v)               # (1+k,)  σ(u_i · v)

                # --- loss (log-vraisemblance négative) ---
                total_loss += -(np.log(scores[0] + eps) +
                                np.sum(np.log(1.0 - scores[1:] + eps)))

                # --- gradients ---
                grad = scores - labels                      # (1+k,)
                grad_v = grad @ u                           # (dim,)
                grad_u = np.outer(grad, v)                  # (1+k, dim)

                # --- mise à jour SGD ---
                self.W_out[idxs] -= self.lr * grad_u
                self.W_in[target] -= self.lr * grad_v

            losses.append(total_loss / len(training_data))

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch + 1:>4}/{epochs} - loss: {losses[-1]:.4f}")

        return losses

    # ------------------------------------------------------------------ #
    #  Récupération d'un embedding
    # ------------------------------------------------------------------ #
    def get_embedding(self, word):
        if word not in self.word2idx:
            raise KeyError(f"'{word}' absent du vocabulaire")
        return self.W_in[self.word2idx[word]]

    # ------------------------------------------------------------------ #
    #  Voisins les plus proches (similarité cosinus)
    # ------------------------------------------------------------------ #
    def _nearest(self, vec, exclude=None, top_k=10):
        exclude = exclude or set()
        norms = np.linalg.norm(self.W_in, axis=1) + 1e-10
        sims = (self.W_in @ vec) / (norms * (np.linalg.norm(vec) + 1e-10))
        order = np.argsort(-sims)

        results = []
        for i in order:
            w = self.idx2word[i]
            if w in exclude:
                continue
            results.append((w, float(sims[i])))
            if len(results) >= top_k:
                break
        return results

    def most_similar(self, word, top_k=10):
        if word not in self.word2idx:
            raise KeyError(f"'{word}' absent du vocabulaire")
        return self._nearest(self.get_embedding(word), exclude={word}, top_k=top_k)

    # ------------------------------------------------------------------ #
    #  Analogies : word_a - word_b + word_c   (ex : king - man + woman)
    # ------------------------------------------------------------------ #
    def analogies(self, word_a, word_b, word_c, top_k=5):
        vec = (self.get_embedding(word_a)
               - self.get_embedding(word_b)
               + self.get_embedding(word_c))
        return self._nearest(vec, exclude={word_a, word_b, word_c}, top_k=top_k)

    # ------------------------------------------------------------------ #
    #  PCA 2D maison (via SVD) pour la visualisation
    # ------------------------------------------------------------------ #
    def pca_2d(self, words=None):
        if words is None:
            words = list(self.word2idx.keys())
        X = np.array([self.get_embedding(w) for w in words])
        X = X - X.mean(axis=0)                  # centrage
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        coords = X @ Vt[:2].T                   # projection sur les 2 axes principaux
        return words, coords


# ---------------------------------------------------------------------- #
#  Visualisation (matplotlib facultatif : repli en mode texte si absent)
# ---------------------------------------------------------------------- #
def plot_embeddings(model, words=None, filename="embeddings.png"):
    words, coords = model.pca_2d(words)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        plt.scatter(coords[:, 0], coords[:, 1], color="#3366cc")
        for w, (x, y) in zip(words, coords):
            plt.annotate(w, (x, y), fontsize=11, xytext=(4, 4),
                         textcoords="offset points")
        plt.title("Word2Vec embeddings (PCA 2D)")
        plt.grid(alpha=0.3)
        plt.savefig(filename, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"\nFigure sauvegardée : {filename}")
    except ImportError:
        print("\nmatplotlib indisponible — coordonnées PCA 2D :")
        for w, (x, y) in zip(words, coords):
            print(f"  {w:>12}: ({x:+.3f}, {y:+.3f})")


# ---------------------------------------------------------------------- #
#  Démonstration
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)

    corpus = [
        "the cat sits on the mat",
        "dogs and cats are friends",
        "the dog plays with the ball",
        "cats and dogs live together",
    ]

    model = Word2Vec(embedding_dim=20, learning_rate=0.05, n_negative=5)
    model.build_vocab(corpus, min_count=1)
    print(f"Taille du vocabulaire : {model.vocab_size}")

    training_data = model.generate_training_data(corpus, window_size=2)
    print(f"Nombre de couples (target, context) : {len(training_data)}\n")

    model.train(training_data, epochs=2000, verbose=True)

    print("\nMots les plus proches de 'cat' :")
    for w, s in model.most_similar("cat", top_k=5):
        print(f"  {w:>10}  cos={s:+.3f}")

    print("\nMots les plus proches de 'dog' :")
    for w, s in model.most_similar("dog", top_k=5):
        print(f"  {w:>10}  cos={s:+.3f}")

    print("\nAnalogie  cat - cats + dogs  ≈ ?")
    for w, s in model.analogies("cat", "cats", "dogs", top_k=3):
        print(f"  {w:>10}  cos={s:+.3f}")

    plot_embeddings(model)
