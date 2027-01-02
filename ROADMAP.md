# Roadmap

What comes next, roughly in this order. An item is removed when it is finished
and added to the table in the README. Everything must work offline: use
scikit-learn's built-in datasets, its make_* generators, or small data made up
in the code and clearly labelled as made up.

## Algorithms
- Learning to rank: put things in order from pairs such as "this one before that one", with columns
- Evolution strategies: send out a crowd of guesses, and move towards the good ones
- Hopfield network: a memory that repairs damaged patterns
- Dyna-Q: learn a model of the world, and practise in it between real steps
- Label spreading: name a few rows, and let neighbours pass the names on
- Partial pooling: small groups borrow strength from the others

## Projects
- Fair table: made-up leagues where some only play weak teams, by number of wins against Bradley-Terry
- Early or false alarm: CUSUM on the mistakes of a model at work, and what each limit costs
- What are they about: topics in made-up notes, and what happens with too few or too many
- The trap: how many rounds does tree search need to see one single strong answer?
- A small student: does a small network learn digits better from a large one than from the labels?
