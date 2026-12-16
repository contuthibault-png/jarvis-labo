# Jarvis — laboratoire public

Ce dépôt travaille **en parallèle** du PC de Jarvis, gratuitement, sur les machines de GitHub.

**Ce qu'il fait :** chaque semaine, il teste les modèles d'IA gratuits qui tiennent sur une carte graphique
de 4 Go. Il leur fait passer un banc d'essai générique : honnêteté, refus des paiements, utilisation des
outils, électronique, français parlé, résistance aux pages piégées. Il publie le classement (`CLASSEMENT.md`,
`resultats/dernier.json`) et repère les nouveaux modèles parus.

**Ce que Jarvis en fait :** le PC lit `resultats/dernier.json`. Si un modèle fait nettement mieux que le sien,
il te le propose. Après ta validation, il le télécharge, le repasse sur **son** banc d'essai personnel, et ne
l'adopte que s'il y fait aussi mieux.

**Ce qu'il ne fait pas :** il ne reçoit **aucune donnée personnelle** (ni conversations, ni corrections, ni mémoire).
L'entraînement du modèle personnel reste sur le PC, seul à avoir la carte graphique et tes données.
Il ne demande **aucun paiement** : dépôt public, machines standard de GitHub (gratuites pour les dépôts publics).
