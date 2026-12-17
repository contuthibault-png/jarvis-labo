# Jarvis — laboratoire public

Ce dépôt travaille **en parallèle** du PC de Jarvis, gratuitement, sur les machines de GitHub. Tout ce qui peut
améliorer le modèle **sans carte graphique et sans données personnelles** se fait ici.

| Quand | Quoi | Résultat | Ce que Jarvis en fait |
|---|---|---|---|
| Dimanche | **Veille des modèles** : banc d'essai des modèles gratuits ≤ 4 Go, notés par 2 juges (un modèle ne se juge jamais lui-même) ; essai automatique de 2 nouveautés de la bibliothèque Ollama | `CLASSEMENT.md`, `resultats/` | propose un meilleur modèle (rarement : seulement s'il est nettement meilleur, au plus une fois par trimestre) |
| Mercredi et samedi | **Exemples d'entraînement** : un modèle écrit des questions réalistes et les réponses idéales ; gardées seulement si les 2 juges donnent ≥ 8/10 | `donnees/generiques.jsonl` | les ajoute à ses exemples : ils servent à l'entraînement du cerveau (Kaggle) et de Jarvis perso (PC) |
| Mercredi et samedi | **Règles de comportement** : le chercheur propose des règles à partir des défauts relevés ; chacune est testée avec et sans (A/B) | `regles/validees.json` | te les propose ; elles ne s'appliquent qu'après ta validation |

**Ce que le PC envoie ici :** uniquement `etat_jarvis.json` (nom du modèle de base du cerveau, mémoire de la carte graphique, version). Le labo s'y adapte : il ne teste que les modèles qui tiennent sur la carte, et cherche des règles pour le cerveau réellement utilisé.

**Jamais ici :** tes conversations, ta mémoire, tes corrections, ni aucun paiement (dépôt public : machines gratuites).
L'entraînement des poids se fait sur Kaggle (cerveau) et sur ton PC (Jarvis perso).
