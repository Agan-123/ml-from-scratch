"""A spam filter: naive Bayes on word counts.

The messages below are made up for this project, so that it runs offline. They
are few and simple, so the scores show how the method works, not how well it
would do on real email.

Each fold learns its own vocabulary from its training messages only. Learning
it from all messages would quietly give the model words from the test set.

Run from the main folder: python -m projects.spam
"""

import numpy as np

from mlscratch.cross_validation import k_fold
from mlscratch.metrics import accuracy, precision_recall_f1, roc_auc
from mlscratch.naive_bayes import MultinomialNB
from mlscratch.text import WordCounter

# Made-up messages: 1 is spam, 0 is a normal message.
MESSAGES = [
    (1, "WIN a FREE holiday now! Click the link to claim your prize"),
    (1, "Congratulations, you have won 1000 pounds cash. Call now to claim"),
    (1, "Cheap loans approved today, no credit check, apply now"),
    (1, "Your account is locked. Click here to verify your password urgently"),
    (1, "Limited offer: buy one get one free, click to order today"),
    (1, "You are our lucky winner! Claim your free phone now"),
    (1, "Earn money fast working from home, click for details"),
    (1, "URGENT: your parcel is waiting, pay the small fee at this link"),
    (1, "Exclusive deal just for you, 90 percent off, order now"),
    (1, "Final notice: claim your cash prize before midnight"),
    (1, "Lose weight fast with this one simple trick, buy now"),
    (1, "Free entry to win a new car, text WIN to enter"),
    (1, "Your bank needs you to confirm your details, click the secure link"),
    (1, "Hot singles in your area want to meet, click now"),
    (1, "Get rich quick with crypto, guaranteed profit, join today"),
    (1, "You have been selected for a free gift card, claim it now"),
    (1, "Act now! Prices this low will not last, order today"),
    (1, "Win cash every day, no purchase needed, click to play"),
    (1, "Your subscription expired, update your payment details at this link"),
    (1, "Double your money in one week, limited places, apply now"),
    (0, "Are we still meeting for lunch tomorrow?"),
    (0, "Can you send me the notes from today's lecture?"),
    (0, "The train is late, I will be there in twenty minutes"),
    (0, "Happy birthday! Hope you have a great day"),
    (0, "Don't forget to bring the charger when you come"),
    (0, "I finished the report, could you check it before Friday?"),
    (0, "Mum says dinner is at seven, see you then"),
    (0, "Thanks for your help with the project yesterday"),
    (0, "Shall we watch the match at my place on Saturday?"),
    (0, "The meeting has moved to room 4 after lunch"),
    (0, "Can you pick up some milk and bread on the way home?"),
    (0, "Good luck in your exam tomorrow, you will do great"),
    (0, "I left my umbrella in your car, can I get it later?"),
    (0, "The plumber is coming at ten, can you let him in?"),
    (0, "Here are the photos from the trip, they came out well"),
    (0, "Let me know when you are free to talk about the plan"),
    (0, "Running ten minutes late, start without me"),
    (0, "Did you see the email from the teacher about homework?"),
    (0, "We need to book the hall for the party next month"),
    (0, "Call me when you get home so I know you are safe"),
]

NEW_MESSAGES = [
    "Claim your free prize now, click the link",
    "Can we move lunch to tomorrow?",
    "Free lunch tomorrow at the meeting, see you there",
]


def main():
    labels = np.array([label for label, _ in MESSAGES])
    texts = [text for _, text in MESSAGES]
    print(f"{len(texts)} made-up messages, {labels.sum()} of them spam\n")

    guesses, spam_chance = np.zeros(len(texts), dtype=int), np.zeros(len(texts))
    for train, test in k_fold(len(texts), k=5):
        counter = WordCounter().fit([texts[i] for i in train])
        model = MultinomialNB().fit(counter.transform([texts[i] for i in train]), labels[train])
        counts = counter.transform([texts[i] for i in test])
        guesses[test] = model.predict(counts)
        spam_chance[test] = model.predict_proba(counts)[:, 1]
    precision, recall, _ = precision_recall_f1(labels, guesses)
    print("Each message tested by a model that never saw it (5 folds):")
    print(f"  accuracy {accuracy(labels, guesses):.1%}, precision {precision:.1%}, "
          f"recall {recall:.1%}, AUC {roc_auc(labels, spam_chance):.3f}")
    for i in np.flatnonzero(guesses != labels):
        print(f"  wrong: {texts[i]!r} ({spam_chance[i]:.0%} spam)")

    counter = WordCounter().fit(texts)
    model = MultinomialNB().fit(counter.transform(texts), labels)
    # How many times more likely each word is in spam than in normal messages.
    ratio = model.log_word_chance_[1] - model.log_word_chance_[0]
    words = np.array(counter.vocabulary_)
    order = np.argsort(ratio)
    print("\nWords that point most to spam: " + ", ".join(words[order[::-1][:8]]))
    print("Words that point most to normal: " + ", ".join(words[order[:8]]))

    print("\nNew messages, with the model trained on all of them:")
    for text, chance in zip(NEW_MESSAGES, model.predict_proba(counter.transform(NEW_MESSAGES))[:, 1]):
        print(f"  {chance:5.0%} spam: {text}")


if __name__ == "__main__":
    main()
