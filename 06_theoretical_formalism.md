# Partie 6 — Formalisme théorique (annexe comparative)

Le formalisme du couple gagnant (TF-IDF + SVM linéaire) est développé dans
`report.md` §6. Ce document complète l'analyse par une présentation des
embeddings contextuels — au cas où la méthode gagnante aurait été SBERT —
et une comparaison avec Word2Vec, Doc2Vec, GloVe.

---

## 1. Sentence-BERT

### 1.1 Principe général

Sentence-BERT (SBERT) est un modèle Transformer dérivé de **BERT** (Devlin et al., 2019)
et adapté par Reimers et Gurevych (2019) pour produire des **embeddings de phrases**
de taille fixe et sémantiquement comparables (ex. via cosine similarity).

La représentation est *contextuelle* : un même mot reçoit un vecteur différent selon
son contexte, contrairement à Word2Vec qui produit un vecteur unique par mot.

### 1.2 Mécanisme d'attention (self-attention)

L'élément central du Transformer est l'**attention multi-tête**. Pour une séquence
d'entrée $X \in \mathbb{R}^{n \times d}$ ($n$ tokens, dimension $d$), on calcule :

$$
Q = XW^Q,\quad K = XW^K,\quad V = XW^V
$$

où $W^Q, W^K, W^V \in \mathbb{R}^{d \times d_k}$ sont des matrices apprises.

La **scaled dot-product attention** est définie par :

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left( \frac{QK^\top}{\sqrt{d_k}} \right) V
$$

Le facteur $\sqrt{d_k}$ stabilise les gradients pour des dimensions élevées.

L'attention **multi-tête** combine $h$ têtes parallèles :

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O
$$

Chaque couche du Transformer empile MultiHead-Attention + Feed-Forward + LayerNorm +
connexions résiduelles.

### 1.3 Pré-entraînement de BERT

BERT est pré-entraîné avec deux objectifs :

1. **Masked Language Modeling (MLM)** : 15 % des tokens sont masqués, et le modèle doit
   prédire les tokens d'origine. Pour un token masqué $x_m$ :

   $$
   \mathcal{L}_{\text{MLM}} = -\sum_{m \in \mathcal{M}} \log P(x_m \mid x_{\setminus m}; \theta)
   $$

2. **Next Sentence Prediction (NSP)** : prédire si une phrase B suit la phrase A.

### 1.4 Pooling Sentence-BERT

À partir de BERT, SBERT produit un vecteur de phrase $u \in \mathbb{R}^{d}$ par
**mean-pooling** sur la sortie de la dernière couche :

$$
u = \frac{1}{n} \sum_{i=1}^{n} h_i
$$

où $h_i$ est l'embedding contextuel du token $i$.

SBERT est *fine-tuné* sur des paires de phrases (objectifs cosine, triplet, NLI) afin
que la distance cosinus entre $u_a$ et $u_b$ reflète leur similarité sémantique.

### 1.5 Hyperparamètres clés

| Hyperparamètre | Valeur (MiniLM-L6) | Effet |
|----------------|--------------------|-------|
| $d$ (dim embedding) | 384 | Capacité de représentation |
| $h$ (têtes attention) | 12 | Diversité de l'attention |
| $L$ (couches) | 6 | Profondeur / capture |
| $n_{\max}$ (longueur) | 256 tokens | Coût quadratique de l'attention en $n$ |
| Vocab (WordPiece) | ~30k | Sous-mots, gère l'OOV |

### 1.6 Complexité

L'attention coûte $\mathcal{O}(n^2 \cdot d)$ par couche ; pour des phrases courtes
($n \le 256$) le coût reste raisonnable. À l'inférence (CPU), SBERT-MiniLM tourne à
~2–5 ms par phrase.

---

## 2. Comparaison avec les autres embeddings

### 2.1 Bag-of-Words / TF-IDF

Représentation **fréquentielle**, sans ordre des mots. Pour un vocabulaire $V$, le
vecteur d'un document $d$ est $x_d \in \mathbb{R}^{|V|}$ avec :

- **BoW** : $x_{d,v} = \mathrm{count}(v, d)$
- **TF-IDF** : $x_{d,v} = \mathrm{tf}(v,d) \cdot \log\!\left(\frac{N}{\mathrm{df}(v)}\right)$

Avantages : très rapide, baseline excellente sur des textes longs/lexicalement
distincts. Inconvénients : pas de sémantique, sparsité énorme.

### 2.2 Word2Vec (Mikolov et al., 2013)

Apprend un vecteur $v_w \in \mathbb{R}^d$ par mot. Objectif **Skip-gram** :

$$
\mathcal{L} = -\sum_{t=1}^{T} \sum_{-c \le j \le c, j \neq 0} \log P(w_{t+j} \mid w_t)
$$

avec $P(w_O \mid w_I) = \dfrac{\exp(v'_{w_O}{}^\top v_{w_I})}{\sum_{w \in V} \exp(v'_{w}{}^\top v_{w_I})}$.

En pratique on remplace le softmax par du **negative sampling** (efficacité $\mathcal{O}(k)$
au lieu de $\mathcal{O}(|V|)$).

Limites : représentation **statique**, pas contextuelle.

### 2.3 Doc2Vec (Le & Mikolov, 2014)

Extension de Word2Vec avec un vecteur de document $d_i$ ajouté en entrée :

$$
P(w_t \mid w_{t-c},\dots,w_{t+c}, d_i)
$$

Bon compromis entre BoW et embeddings contextuels.

### 2.4 GloVe (Pennington et al., 2014)

Optimise une factorisation pondérée de la matrice de co-occurrence $X$ :

$$
J = \sum_{i,j} f(X_{ij})\, (w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij})^2
$$

Combine forces du comptage global (LSA) et de la prédiction locale (Word2Vec).

---

## 3. Pourquoi SBERT reste compétitif sur la détection humain/IA

1. **Contextualité** : les LLM produisent des textes très bien construits ; seules les
   représentations contextuelles capturent les *patterns subtils* (cohésion lexicale
   anormale, tournures stéréotypées) qu'une simple TF-IDF rate.
2. **Capacité pré-entraînée** : SBERT bénéficie d'un pré-entraînement massif (corpus
   Wikipédia + BookCorpus + NLI), bien au-delà du corpus du projet.
3. **Compactage de la phrase** : un vecteur dense (384-d) reste petit donc rapide à
   classifier avec une régression logistique ou un MLP.

Cependant, sur des datasets très lexicalement séparés (humain = essais d'étudiants,
IA = sortie GPT-3.5), TF-IDF + LogReg peut rivaliser voire dépasser BERT. Le choix
"meilleur" dépend du corpus — c'est précisément ce que cette étude évalue.

---

## 4. Références

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep
  Bidirectional Transformers for Language Understanding.* NAACL.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks.* EMNLP.
- Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
- Mikolov, T. et al. (2013). *Distributed Representations of Words and Phrases and their
  Compositionality.* NeurIPS.
- Le, Q. V., & Mikolov, T. (2014). *Distributed Representations of Sentences and
  Documents.* ICML.
- Pennington, J., Socher, R., & Manning, C. (2014). *GloVe: Global Vectors for Word
  Representation.* EMNLP.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
- Řehůřek, R., & Sojka, P. (2010). *Software Framework for Topic Modelling with Large
  Corpora (Gensim).* LREC.
