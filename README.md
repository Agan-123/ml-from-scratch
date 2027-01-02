# ml-from-scratch

Machine learning algorithms written with only NumPy, to learn how they really
work. The tests check each one, most of them against scikit-learn. Small
projects then use them on real data.

## Run it

```
python -m venv .venv
.venv\Scripts\activate          # Linux and Mac: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

What comes next is in [ROADMAP.md](ROADMAP.md).

## What is here

| Part | What it does |
|------|--------------|
| [metrics](mlscratch/metrics.py) | Accuracy, precision, recall, F1, R2, ROC curves, AUC, precision-recall curves for rare cases, calibration curves that show if probabilities are honest, and two scores for groups: the silhouette, which needs no true labels, and the adjusted Rand index, which compares two groupings |
| [preprocessing](mlscratch/preprocessing.py) | Split data into training and test parts, scale columns, and add polynomial columns |
| [cross_validation](mlscratch/cross_validation.py) | Score a model k times, each time testing on a different part of the data, and grid-search its settings |
| [linear_regression](mlscratch/linear_regression.py) | Predict a number, solved exactly or by gradient descent |
| [ridge](mlscratch/ridge.py) | Linear regression that keeps weights small, for columns that look alike |
| [lasso](mlscratch/lasso.py) | Linear regression that sets the weights of useless columns to exactly zero |
| [elastic_net](mlscratch/elastic_net.py) | Ridge and lasso in one model: drops useless columns, and shares the weight between columns that look alike |
| [bayesian_regression](mlscratch/bayesian_regression.py) | Keep all lines that fit instead of the single best one: the mean of them is ridge regression, and their spread says how unsure a prediction is. It finds its own settings without rows kept aside |
| [quantile_regression](mlscratch/quantile_regression.py) | A line with a chosen share of the rows below it: two of them make a range, and the one in the middle, the median, is hardly moved by wild values |
| [huber](mlscratch/huber.py) | A straight line that a few wild values cannot pull away: small errors count as squares, large ones only by their size, and it works out by itself what is large |
| [poisson_regression](mlscratch/poisson_regression.py) | Predict counts, which are never below zero: every weight multiplies the count instead of adding to it, and Newton's method finds the weights in a few steps |
| [survival](mlscratch/survival.py) | How long things last, when some have not ended yet: the Kaplan-Meier curve uses "longer than a year" for exactly what it says, and the log-rank test asks if two groups really differ |
| [bootstrap](mlscratch/bootstrap.py) | How much would the answer change with other rows? Draw new versions of the data from the rows you have, and work the answer out again each time: it gives a range for a mean, a median or a slope without any formula |
| [cox_regression](mlscratch/cox_regression.py) | Which columns make things last longer, when some have not ended yet: at every end it asks "why this one?", and learns a factor on the risk for each column. Concordance tells how often it puts two rows in the right order |
| [metropolis](mlscratch/metropolis.py) | Draw from a belief when you can only say which of two answers is more likely: a random walk that takes good steps always and bad ones sometimes. It also tells how many independent draws the walk is worth |
| [conformal](mlscratch/conformal.py) | Put a range around any model that holds the truth as often as promised, 9 times in 10 for example, even if the model is bad: then the range just gets wide |
| [isotonic](mlscratch/isotonic.py) | The best fit that never goes down, which can also turn overconfident probabilities into honest ones |
| [gaussian_process](mlscratch/gaussian_process.py) | Predict a number and say how unsure the answer is: sure near the data, and honest about knowing nothing far away. It can tune its own settings without rows kept aside |
| [logistic_regression](mlscratch/logistic_regression.py) | Predict the probability of one of two classes |
| [softmax_regression](mlscratch/softmax_regression.py) | Predict the probability of each of many classes |
| [neural_network](mlscratch/neural_network.py) | A neural network with ReLU layers, trained by backpropagation on small random batches, with early stopping, dropout and batch normalisation |
| [convolution](mlscratch/convolution.py) | A convolution layer: small filters slide over an image and light up wherever they match. With max pooling, it makes a small convolutional network |
| [recurrent](mlscratch/recurrent.py) | A recurrent layer: reads a sequence step by step and keeps a memory, trained by backpropagation through time, with gradient clipping |
| [gru](mlscratch/gru.py) | A gated recurrent unit: a memory with gates that decide what to keep, so that it can learn from things that happened long ago |
| [attention](mlscratch/attention.py) | Attention, the building block of transformers: every position learns which others to look at, with one head or several side by side |
| [transformer](mlscratch/transformer.py) | The block that language models stack: attention, then a small network, with layer normalisation and residual connections to keep tall stacks trainable |
| [optimisers](mlscratch/optimisers.py) | Momentum, RMSProp and Adam: faster ways downhill than plain gradient descent |
| [schedules](mlscratch/schedules.py) | Learning rate schedules: large steps at first and small ones at the end, so that training settles instead of jumping around, with an optional warm-up. The neural network can use them |
| [nelder_mead](mlscratch/nelder_mead.py) | Walk downhill without slopes: a triangle flips over its worst corner, stretches on long slopes and shrinks at the bottom. For a cost that you can only measure |
| [simulated_annealing](mlscratch/simulated_annealing.py) | A search for problems without slopes, such as the shortest round trip: it takes some steps that make things worse, many at first and fewer later, and so gets out of small valleys |
| [autodiff](mlscratch/autodiff.py) | A tiny automatic differentiation engine: write the loss, and it finds every gradient by walking the calculation backwards |
| [svm](mlscratch/svm.py) | Separate two classes with the line that leaves the widest margin |
| [kernel_svm](mlscratch/kernel_svm.py) | A support vector machine whose border can bend: nearby support vectors vote through the RBF kernel |
| [random_features](mlscratch/random_features.py) | Random Fourier features: a few hundred random waves stand in for the RBF kernel, so that a fast linear model can bend without comparing all pairs of rows |
| [knn](mlscratch/knn.py) | Let the most similar examples vote |
| [kd_tree](mlscratch/kd_tree.py) | Find the exact nearest neighbours without measuring all distances, by leaving out whole areas that are too far away. It saves nearly all the work with 2 columns, and hardly any with 30 |
| [hashing](mlscratch/hashing.py) | Locality-sensitive hashing: random planes put similar rows in the same drawer, so that only a few rows must be measured, even with many columns. It misses some neighbours, and does not say so |
| [naive_bayes](mlscratch/naive_bayes.py) | Classify with a bell curve per class and column, or with word counts |
| [lda](mlscratch/lda.py) | Linear discriminant analysis: classes as bell curves of one shared shape, and the directions that keep the classes furthest apart |
| [decision_tree](mlscratch/decision_tree.py) | Classify by asking a chain of yes/no questions |
| [regression_tree](mlscratch/regression_tree.py) | Predict a number with yes/no questions; each leaf gives the mean of its rows |
| [random_forest](mlscratch/random_forest.py) | Let many trees, each a little different, vote |
| [gradient_boosting](mlscratch/gradient_boosting.py) | Add small trees one at a time, each one fitting the errors left so far. To classify, the trees add up to log odds for two classes, or to one score per class for more |
| [adaboost](mlscratch/adaboost.py) | Combine many one-question trees, each one trained to fix the rows the ones before got wrong |
| [stacking](mlscratch/stacking.py) | A model that learns how much to trust each of the other models. Every answer it learns from comes from a model that has not seen the row, so learning by heart earns no trust |
| [shapley](mlscratch/shapley.py) | Shapley values: share out one prediction of any model fairly between the columns, by making them known one at a time in every order |
| [kmeans](mlscratch/kmeans.py) | Find groups in data without labels |
| [dbscan](mlscratch/dbscan.py) | Find groups of any shape as crowded areas, and mark lonely points as noise |
| [mean_shift](mlscratch/mean_shift.py) | Every point climbs to the most crowded place near it, and points that meet at the same peak form a group |
| [agglomerative](mlscratch/agglomerative.py) | Start with every point alone and keep joining the closest groups, with four ways to measure "closest" |
| [spectral](mlscratch/spectral.py) | Join every point to its nearest neighbours, and cut that graph where it has the fewest lines: finds moons and rings that k-means cuts in two |
| [gaussian_mixture](mlscratch/gaussian_mixture.py) | Soft clustering: every group is a bell curve with its own shape, fitted by expectation maximisation |
| [isolation_forest](mlscratch/isolation_forest.py) | Find odd points without labels: cut the data at random, and see which rows end up alone after only a few cuts |
| [local_outlier_factor](mlscratch/local_outlier_factor.py) | Find odd points by comparing each one only with its own neighbours, so that a lonely point next to a tight crowd is noticed, even if other areas are emptier still |
| [change_detection](mlscratch/change_detection.py) | CUSUM: add up small surprises, and notice early that something changed. A shift of one spread is found after about 10 values, where looking at single values takes about 44. It also says when the change began |
| [pca](mlscratch/pca.py) | Compress columns while keeping most of the detail |
| [kernel_pca](mlscratch/kernel_pca.py) | PCA that can follow rings and moons: a kernel stands in for columns that are never made |
| [nmf](mlscratch/nmf.py) | Non-negative matrix factorisation: build rows from parts that can only be added, so the parts of a digit are small pieces of ink instead of patterns that cancel each other |
| [ica](mlscratch/ica.py) | Independent component analysis: take mixed signals apart, like two voices in two recordings, by looking for directions that are least like a bell curve |
| [autoencoder](mlscratch/autoencoder.py) | A network that squeezes its input through a narrow middle layer and rebuilds it: like PCA, but it can follow bends. Trained with noise, it learns to clean its input |
| [variational_autoencoder](mlscratch/variational_autoencoder.py) | An autoencoder that can make up new rows: every row becomes a small cloud of codes instead of a point, and the clouds must together look like a bell curve, so a random code gives a sensible row |
| [tsne](mlscratch/tsne.py) | Draw data with many columns as a flat map: neighbours pull on each other, and all other points push |
| [matrix_factorisation](mlscratch/matrix_factorisation.py) | Fill the gaps in a table of ratings by learning a few numbers for every person and every thing |
| [pagerank](mlscratch/pagerank.py) | Which pages matter? Those that a reader who clicks at random visits most. One link from a page that matters can count more than several from pages that nobody visits |
| [bradley_terry](mlscratch/bradley_terry.py) | Who is the strongest, if not everybody has played against everybody? One number per player explains all games, so wins against strong players count for more, and it can guess games that never happened |
| [hidden_markov](mlscratch/hidden_markov.py) | Hidden Markov model: find the most likely hidden story behind a sequence with the Viterbi algorithm, and learn the model from sequences alone |
| [time_warping](mlscratch/time_warping.py) | Dynamic time warping: compare two curves when one of them is slower, by letting points wait for their partners. A window limits how far time may stretch |
| [beam_search](mlscratch/beam_search.py) | Find a likely sequence, such as a sentence, by keeping the best few beginnings alive at every step: always taking the most likely next piece can walk into a trap |
| [kalman](mlscratch/kalman.py) | Kalman filter: follow something that moves from noisy readings, by weighing where it should be by now against what the reading says. It also finds the speed, which nobody measured, and copes with missing readings |
| [particle_filter](mlscratch/particle_filter.py) | Follow something that moves with a crowd of guesses: good guesses are copied and bad ones disappear. The rules can be any code, and the belief can be in two places at once, which a Kalman filter cannot do |
| [q_learning](mlscratch/q_learning.py) | Learn to cross a small grid world from rewards alone, checked against the exact answer from value iteration. Double Q-learning keeps two tables, so that noisy rewards do not make it too hopeful |
| [policy_gradient](mlscratch/policy_gradient.py) | Learn behaviour directly from the rewards of whole walks, without a table of values. It can learn to flip a coin where two places look the same |
| [bandits](mlscratch/bandits.py) | Which slot machine to play next: upper confidence bounds and Thompson sampling keep learning without wasting many plays, while exploring at a fixed rate keeps paying for it |
| [contextual_bandits](mlscratch/contextual_bandits.py) | Which machine to play when every round comes with a hint: a ridge regression per machine gives a guess and a doubt, and the doubt says what is worth trying |
| [tree_search](mlscratch/tree_search.py) | Monte Carlo tree search: choose a move by playing many random games to the end, and look more often at moves that do well. It plays tic-tac-toe without mistakes, knowing only the rules |
| [text](mlscratch/text.py) | Turn text into word counts (a bag of words), and weigh rare words more with TF-IDF |
| [byte_pair](mlscratch/byte_pair.py) | Cut text into pieces as language models do: join the most common neighbours again and again, so common words become one piece and unknown words can still be spelled |
| [word_vectors](mlscratch/word_vectors.py) | Skip-gram with negative sampling: give every word a short list of numbers by guessing its neighbours, so that words used in the same places end up close together |
| [topics](mlscratch/topics.py) | A topic model with Gibbs sampling: every single word gets a random topic at first, and words from the same texts pull each other into the same one, until it is clear what the texts are about |
| [projects/digits](projects/digits.py) | Read handwritten digits: 10 numbers per digit work almost as well as all 64 pixels |
| [projects/tumours](projects/tumours.py) | Compare four models at spotting malignant tumours, and trade false alarms for fewer misses |
| [projects/diabetes](projects/diabetes.py) | Predict diabetes progression, then ask lasso and shuffled columns which measurements matter: both pick triglycerides and body mass index |
| [projects/what_matters](projects/what_matters.py) | Lasso, shuffled columns and Shapley values, where the truth is known: lasso misses a bend and a product, shuffling makes two columns that are nearly copies look less than half as important as they are together, and Shapley shares the credit. On the diabetes data all three agree on the top three |
| [projects/better_together](projects/better_together.py) | Is stacking worth the work? On made-up smooth bends it beats picking the best model in 20 of 20 splits, on the diabetes data in 12, which is close to luck. If it learns from rows that its members have already seen, it is worse there than any single member |
| [projects/wine](projects/wine.py) | Six classifiers on the same wines: the neural network wins at 97.2 %, and k nearest neighbours drops to 70.2 % without scaling |
| [projects/digit_network](projects/digit_network.py) | Our neural network reads digits at about 97 %, four optimisers race, and it shows the digits it found hardest |
| [projects/spam](projects/spam.py) | A spam filter on 40 made-up messages: naive Bayes on word counts catches all the spam and wrongly flags 2 normal messages |
| [projects/bias_variance](projects/bias_variance.py) | Polynomials of growing degree on a noisy sine wave: bias falls, variance rises, and the test error is lowest in between |
| [projects/learning_curves](projects/learning_curves.py) | Four models learn digits from 25 to 1348 examples: most keep improving, while naive Bayes peaks at 400 |
| [projects/too_good](projects/too_good.py) | Predict coin flips from 2000 columns of pure noise: picking the best columns before cross-validation gives 91.0 %, where new patients give 49.9 %. Picking them inside every fold gives an honest 49.6 % |
| [projects/wrong_labels](projects/wrong_labels.py) | Train on digits where 40 % of the labels are false: one nearest neighbour falls from 98.5 % to 60.4 %, while 15 neighbours still get 95.6 %. A network that trains longer learns the mistakes by heart |
| [projects/missing_values](projects/missing_values.py) | Fill gaps with the mean, with neighbours or with a model: with half of the tumour values gone, a model still gives 94.2 % where no gaps give 95.6 % and the mean 91.6 %. On the diabetes data, whose columns say different things, no way of filling helps much |
| [projects/old_data](projects/old_data.py) | A model at work while its made-up world slowly changes: if the rule turns, it falls from 88.2 % to 49.8 %, and only its mistakes show it, not the inputs. Training again on all rows gets 64.7 %, and on the last 10 days 87.9 % |
| [projects/digit_convnet](projects/digit_convnet.py) | A convolutional network against the plain one on moved digits: both fail until they train on moved copies, then it reads 98.9 % with 3.5 times fewer weights |
| [projects/image_colours](projects/image_colours.py) | Compress a made-up sunset with k-means colours: 8 learned colours take 12.8 % of the space with an error of 8.4, where 8 fixed colours give 77.9 |
| [projects/number_of_groups](projects/number_of_groups.py) | Choose k for k-means with the elbow and the silhouette: both find 5 clear groups, and both see too few when groups overlap |
| [projects/sensors](projects/sensors.py) | Find 20 odd readings among 2000 made-up normal ones: checking one column at a time never finds values that clash, an isolation forest finds most, and distances to neighbours find all |
| [projects/city_village](projects/city_village.py) | Odd places on a made-up map with a crowded city and an empty village: the distance to neighbours finds none of the 10 just outside the city and accuses 10 villagers instead, an isolation forest finds 2.8, and the local outlier factor 9.9 |
| [projects/note_search](projects/note_search.py) | Search 20 made-up notes with cosine similarity: TF-IDF puts the right note first for 12 of 14 questions, plain counts for 9, and both fail when the question uses other words |
| [projects/letter_patterns](projects/letter_patterns.py) | One attention head learns to continue repeating letters by looking up what came next last time: 100 % right on patterns it never saw |
| [projects/gestures](projects/gestures.py) | Does it help to let time stretch? If people move unevenly, time warping names 85.0 % of made-up gestures right, and point by point 73.9 %. But it takes a long press for a short one: 81.7 % against 93.9 % |
| [projects/loaded_die](projects/loaded_die.py) | Which rolls came from a loaded die? A hidden Markov model gets 82.3 % right, and 81.8 % after learning the dice from rolls alone, where calling every six loaded gets 72.7 % |
| [projects/tunnel](projects/tunnel.py) | Where is a made-up car in a tunnel without readings? After 30 seconds the speed between the last two readings is 217 m off, a Kalman filter 35 m, and its 95 % range is honest. But with a traffic jam inside, which it cannot know about, that range holds the car for only 7.6 % of the seconds inside |
| [projects/film_ratings](projects/film_ratings.py) | Recommend made-up films from a table that is 64 % empty: two learned numbers per film bring the typical error down to 0.77 stars, where the mean of each film gives 1.08 |
| [projects/digit_map](projects/digit_map.py) | 600 digits on a flat map: the nearest points name the right digit for 60.7 % with PCA, 67.5 % with LDA and 96.8 % with t-SNE, as often as with all 64 pixels |
| [projects/clean_digits](projects/clean_digits.py) | Take noise off digits: an autoencoder cuts the error per pixel from 0.40 to 0.17, and PCA to 0.21. Yet nearest neighbours read 92.4 % of the noisy digits and only 86.4 % of the cleaned ones |
| [projects/new_digits](projects/new_digits.py) | Can a network read digits that another one made up? It is sure of 89.0 % of real ones, and of less than half from any made-up source. Yet a network taught by nothing but named noise reads 95.5 % of real digits, so that score says nothing about the drawings |
| [projects/rare_tumours](projects/rare_tumours.py) | The same weak model, tested where malignant tumours get rarer: AUC stays at 0.81, while average precision falls from 0.67 to 0.21, and finding 80 % of the cases means that 89 % of the alarms are false |
| [projects/honest_probabilities](projects/honest_probabilities.py) | Naive Bayes claims 99 % or more for 96 % of tumours and is wrong on 4.4 % of those; isotonic regression cuts that to 1.7 %, but learned from 71 tumours it still says 0 % and 100 %. Logistic regression was honest from the start |
| [projects/honest_ranges](projects/honest_ranges.py) | Ranges that should hold the truth for 90 % of diabetes patients: with one width for all they hold 91.1 %, but 96.1 % where the prediction is low and 87.0 % where it is high. A width for each group gives 89.4 % and 91.3 % |
| [projects/customers](projects/customers.py) | When do made-up customers leave? Looking only at those who left says that 8.8 % stay longer than a year, where the truth is 56.6 % and the Kaplan-Meier curve says 56.9 %. The risk seems to fall with time, but nobody changed: those who only try it leave first |
| [projects/group_shapes](projects/group_shapes.py) | Seven ways to find groups on five made-up shapes: a Gaussian mixture is best on bell curves, single linkage on moons and rings. Spectral clustering does well on four of the five, and DBSCAN is never lost, if its distance is about right |
| [projects/network_helpers](projects/network_helpers.py) | Batch normalisation, dropout or early stopping? With two hidden layers none changes much on digits. With ten layers and a high learning rate, batch normalisation lifts 40.8 % to 93.1 % after 5 passes |
| [projects/learning_rates](projects/learning_rates.py) | When does it help to change the learning rate? Going down along a cosine lifts plain gradient descent from 91.1 % to 96.1 % on digits, but hurts if the rate was already too small. Warming up helps Adam in a deep network at a high rate: 84.1 % becomes 91.1 % |
| [projects/two_blocks](projects/two_blocks.py) | One transformer block or two? Both continue repeating patterns 100 % right, but when a pattern jumps, one block gives the look-up answer in 63 % of the cases and two in 94 %. In made-up phone books two blocks find every number, one block 88 % |
| [projects/one_block](projects/one_block.py) | What does the single block do instead of a look-up? It measures how far back the same letter was, and takes that as the length of a round. So it fails on longer patterns: at most 4 % right with 6 letters, where two blocks get 90 % or more |
| [projects/many_rows](projects/many_rows.py) | A kernel SVM against random Fourier features on a made-up chessboard: with 4000 rows the SVM gets 91.6 % in 1.6 seconds, and 300 waves get 90.3 % in 0.05. In the same time as the SVM, 1000 waves learn from 32000 rows and get 92.2 % |
| [projects/how_far_back](projects/how_far_back.py) | Which letter came first? A plain recurrent layer has trouble after 20 steps and only guesses after 80. A GRU remembers all 80, if its keep gate starts nearly open, and attention finds the letter at any distance |
| [projects/next_experiment](projects/next_experiment.py) | Which settings should you try next? After 16 tries a Gaussian process is within half a point of the best SVM in 19 of 20 runs, luck in 14, and an even grid can miss the good area |
| [projects/round_trip](projects/round_trip.py) | The shortest trip through 50 made-up towns: in a hurry, start from nearest town first and only walk downhill, 614 km against 733 km for annealing. With 25 times more steps annealing wins on 18 of 20 maps, 579 km against 602 |
| [projects/slippery_floors](projects/slippery_floors.py) | How much should Q-learning explore? On a dry floor not at all; on a slippery one, never exploring loses 0.19 of the best way's value, half random steps lose nothing, and only random steps lose 0.14 |
