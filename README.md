# Word2Vec *from scratch* — Skip-gram + Negative Sampling

Implémentation pédagogique mais fidèle de **Word2Vec** en **NumPy pur**, sans aucune
bibliothèque d'*embedding* (pas de `gensim`, `torch.nn.Embedding`, ni `keras`). Les
gradients sont dérivés et codés à la main, l'optimisation se fait par descente de
gradient stochastique (SGD).

> Projet réalisé par **Rachid Ghodbane** dans le cadre de l'UE *Traitement Automatique
> des Langages Naturels*, encadré par le Professeur **François Jacquenet**.
> L3 Informatique — Université Jean Monnet, Saint-Étienne — 2025/2026.

---

## Sommaire

- [Aperçu](#aperçu)
- [Fonctionnalités](#fonctionnalités)
- [Installation](#installation)
- [Utilisation rapide](#utilisation-rapide)
- [Architecture de la classe `Word2Vec`](#architecture-de-la-classe-word2vec)
- [Fondements théoriques](#fondements-théoriques)
- [Détails techniques](#détails-techniques)
- [Exemple de sortie](#exemple-de-sortie)
- [Limites](#limites)
- [Structure du projet](#structure-du-projet)
- [Ressources](#ressources)

---

## Aperçu

Word2Vec apprend des représentations vectorielles **denses** de faible dimension
(*word embeddings*) à partir d'un corpus de texte brut. L'idée repose sur
l'**hypothèse distributionnelle** : des mots apparaissant dans des contextes
similaires ont des sens similaires. Le modèle ici implémenté est le **Skip-gram avec
Negative Sampling (SGNS)** : on prédit le contexte à partir du mot central, en
reformulant la tâche en une classification binaire (vrais couples vs. couples
aléatoires).

## Fonctionnalités

- Tokenisation simple du corpus
- Construction du vocabulaire avec comptage des fréquences
- Génération des couples `(target, context)` par fenêtre glissante
- Modèle Skip-gram à deux matrices (`W_in` / `W_out`)
- **Negative sampling** avec distribution unigramme `^0.75` (5 à 10 négatifs)
- Descente de gradient manuelle (SGD), gradients dérivés à la main
- Similarité cosinus et plus proches voisins (`most_similar`)
- **Analogies vectorielles** (`king - man + woman`)
- **PCA 2D maison** (via SVD NumPy) + visualisation matplotlib optionnelle
- Affichage de la **loss** pendant l'entraînement

## Installation

Le seul prérequis obligatoire est **NumPy**. `matplotlib` est facultatif (uniquement
pour sauvegarder la figure des embeddings ; sans lui, les coordonnées sont affichées
en texte).

```bash
pip install numpy
pip install matplotlib   # optionnel, pour la visualisation
```

## Utilisation rapide

```bash
python word2vec.py
```

Ou en tant que module :

```python
from word2vec import Word2Vec, plot_embeddings

corpus = [
    "the cat sits on the mat",
    "dogs and cats are friends",
    "the dog plays with the ball",
    "cats and dogs live together",
]

model = Word2Vec(embedding_dim=20, learning_rate=0.05, n_negative=5)
model.build_vocab(corpus, min_count=1)

data = model.generate_training_data(corpus, window_size=2)
losses = model.train(data, epochs=2000)

print(model.most_similar("cat", top_k=5))
print(model.analogies("cat", "cats", "dogs", top_k=3))

plot_embeddings(model)   # -> embeddings.png (ou affichage texte)
```

## Architecture de la classe `Word2Vec`

| Méthode | Rôle |
|---|---|
| `__init__(vocab_size, embedding_dim, learning_rate, n_negative)` | Hyperparamètres |
| `tokenize(sentence)` | Tokenisation (minuscules + espaces) |
| `build_vocab(corpus, min_count)` | Vocabulaire, init des matrices, table de bruit |
| `generate_training_data(corpus, window_size)` | Couples `(target, context)` |
| `sigmoid(x)` | Sigmoïde stable numériquement |
| `train(training_data, epochs)` | Boucle SGD, renvoie la liste des loss |
| `get_embedding(word)` | Vecteur d'un mot (`W_in`) |
| `most_similar(word, top_k)` | Plus proches voisins (cosinus) |
| `analogies(word_a, word_b, word_c)` | `a - b + c` puis voisin le plus proche |
| `pca_2d(words)` | Projection 2D par SVD |

## Fondements théoriques

**Objectif Skip-gram** — maximiser la log-vraisemblance du contexte :

```
J(θ) = (1/T) Σ_t Σ_{-c≤j≤c, j≠0} log p(w_{t+j} | w_t)
```

**Negative sampling** — pour un couple positif `(w, c)` et `k` négatifs `n_i` :

```
ℓ(w,c) = log σ(u_c · v_w) + Σ_i log σ(-u_{n_i} · v_w)
```

avec la sigmoïde `σ(x) = 1 / (1 + e^{-x})`.

**Distribution de bruit** — les négatifs sont tirés selon :

```
P_n(w) = f(w)^{0.75} / Σ_w' f(w')^{0.75}
```

**Gradient** — avec l'étiquette `t_j` (1 pour le vrai contexte, 0 pour les négatifs)
et le score `s_j = σ(u_j · v_w)`, tout se ramène à une forme unique :

```
∂L/∂(u_j · v_w) = s_j - t_j
∂L/∂u_j        = (s_j - t_j) · v_w
∂L/∂v_w        = Σ_j (s_j - t_j) · u_j
```

C'est exactement ce que calcule la boucle d'entraînement
(`grad = scores - labels`). La dérivation complète, avec démonstration et formules
LaTeX, figure dans **`rapport.pdf`**.

## Détails techniques

- **Deux matrices** : `W_in` (vecteurs centraux, embeddings finaux) et `W_out`
  (vecteurs de contexte). Cette dualité simplifie les gradients.
- **Initialisation** : `W_in` uniforme centrée réduite par `1/d` ; `W_out` à zéro.
- **Stabilité** : l'argument de l'exponentielle est tronqué dans `[-50, 50]`.
- **Évaluation** : similarité cosinus `cos(a,b) = (a·b) / (‖a‖·‖b‖)`.
- **PCA** : centrage des données puis `np.linalg.svd`, projection sur les 2
  premières composantes principales.

## Exemple de sortie

```
Taille du vocabulaire : 16
Nombre de couples (target, context) : 64

Epoch    1/2000 - loss: 4.1588
...
Epoch 2000/2000 - loss: 1.7326

Mots les plus proches de 'cat' :
         mat  cos=+0.921
        dogs  cos=+0.871
         ...
```

## Limites

Le corpus jouet (4 phrases, 16 mots) sert uniquement de démonstration : il est trop
petit pour faire émerger une vraie sémantique ou des analogies fiables. Pour de vrais
résultats, il faut un corpus de plusieurs millions de tokens. Le tirage des négatifs
est fait mot par mot (boucle Python), à vectoriser pour passer à l'échelle. Le
sous-échantillonnage des mots fréquents et la fenêtre dynamique ne sont pas activés
par défaut.

## Structure du projet

```
.
├── word2vec.py     # Implémentation complète + démonstration
├── rapport.pdf     # Rapport académique (théorie, formules, dérivations)
├── rapport.tex     # Source LaTeX du rapport
└── README.md       # Ce fichier
```

## Ressources

- **Stanford CS224N — Natural Language Processing with Deep Learning** : support de
  cours et notes (conférences sur les *Word Vectors* et le *Negative Sampling*).
  <https://web.stanford.edu/class/cs224n/>
  
