"""Support ticket routing demo. All examples are fictional."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

TRAIN = {
    "Technical": [
        "The application crashes when I open it", "The dashboard is not loading",
        "I get an error when uploading a file", "The website keeps freezing",
        "The API returns a server error", "The mobile app stops responding",
        "Export to PDF fails every time", "The software installation is stuck",
        "My screen shows a blank page", "The search feature is broken",
        "The system is very slow today", "The integration cannot connect",
        "A bug prevents me from saving changes", "The download button does not work",
    ],
    "Billing": [
        "I was charged twice for my subscription", "Please send a copy of my invoice",
        "My payment card was declined", "I want a refund for the last payment",
        "The monthly fee is incorrect", "There is an unexpected charge on my bill",
        "How can I update my billing address", "I need a receipt for accounting",
        "My bank shows a duplicate transaction", "Why did the subscription price increase",
        "Please correct the tax on this invoice", "I paid but the invoice is still unpaid",
        "The discount was not applied to my order", "Can I switch to annual billing",
    ],
    "Account": [
        "I forgot my password", "Please reset my login credentials",
        "I cannot access my account", "How do I change my email address",
        "My account is locked", "I need to enable two factor authentication",
        "The verification code never arrived", "Please remove my old account",
        "I want to change my profile name", "I cannot sign in with my new password",
        "How do I add another user to my account", "Someone accessed my account",
        "I lost access to my authentication device", "Please update my account permissions",
    ],
    "General": [
        "What are your customer service opening hours", "Do you offer a free trial",
        "Where can I find the user guide", "Can I book a product demonstration",
        "Is the service available in Sweden", "Do you have training for new customers",
        "I would like to learn about your products", "How can I contact the sales team",
        "Is there a student plan available", "Please share your product documentation",
        "What languages does your service support", "Can you recommend a plan for a small business",
        "Do you offer onboarding sessions", "Where is your office located",
    ],
}
HOLDOUT = {
    "Technical": ["The dashboard freezes after an update", "File export gives an error", "The search function crashes"],
    "Billing": ["I need a refund for a duplicate charge", "Can you email my latest invoice", "My card payment was rejected"],
    "Account": ["I cannot reset my password", "My login verification code is missing", "How do I unlock my account"],
    "General": ["Can we arrange a product demo", "Where is the user documentation", "What are your support opening hours"],
}
LABELS = sorted(TRAIN)


def flatten(groups):
    return [(message, label) for label, messages in groups.items() for message in messages]


def train_model():
    examples = flatten(TRAIN)
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, random_state=42),
    ).fit([x for x, _ in examples], [y for _, y in examples])


def route_ticket(model, message, threshold=0.45):
    if not message.strip():
        raise ValueError("Enter a non-empty ticket.")
    scores = dict(zip(model.classes_, model.predict_proba([message])[0]))
    label = max(scores, key=scores.get)
    return {
        "suggested_queue": label,
        "score": float(scores[label]),
        "needs_review": bool(scores[label] < threshold),
        "scores": {k: float(v) for k, v in scores.items()},
    }


def evaluate(model):
    examples = flatten(HOLDOUT)
    expected = [y for _, y in examples]
    predicted = model.predict([x for x, _ in examples])
    return {
        "report": classification_report(expected, predicted, labels=LABELS, output_dict=True, zero_division=0),
        "matrix": confusion_matrix(expected, predicted, labels=LABELS),
        "count": len(expected),
    }
