# src/text_preparation.py
import re
import nltk
from nltk.corpus   import stopwords
from nltk.stem     import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize

nltk.download('punkt',                      quiet=True)
nltk.download('punkt_tab',                  quiet=True)
nltk.download('stopwords',                  quiet=True)
nltk.download('wordnet',                    quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)


class BasicPreparation:
    """
    NLP Pipeline — Basic Preparation (from your whiteboard):
    (1) Tokenization → sentence / word
    (2) Stop word removal
    (3) Stemming / Lemmatization
    (4) Removing punctuation
    (5) Lowercase operation
    """

    def __init__(self, use_lemma: bool = True):
        self.stemmer    = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.use_lemma  = use_lemma
        # Keep negations — they matter for profanity context
        self._keep = {'no', 'not', 'nor', 'never', 'neither',
                      'nobody', 'nothing', 'nowhere'}

    def lowercase(self, text: str) -> str:                  # (5)
        return str(text).lower()

    def remove_punctuation(self, text: str) -> str:         # (4)
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    def tokenize_words(self, text: str) -> list:            # (1) word
        return word_tokenize(text)

    def tokenize_sentences(self, text: str) -> list:        # (1) sentence
        return sent_tokenize(text)

    def remove_stopwords(self, tokens: list) -> list:       # (2)
        return [t for t in tokens
                if t not in self.stop_words or t in self._keep]

    def normalize(self, tokens: list) -> list:              # (3)
        if self.use_lemma:
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        return [self.stemmer.stem(t) for t in tokens]

    def prepare(self, text: str) -> str:
        """Full pipeline → returns clean string ready for vectorization."""
        text   = self.lowercase(text)
        text   = self.remove_punctuation(text)
        tokens = self.tokenize_words(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.normalize(tokens)
        return ' '.join(tokens)


class AdvancedPreparation:
    """
    NLP Pipeline — Advanced Preparation (from your whiteboard):
    (1) Parts of speech tags
    (2) Parsing
    (3) Coreference resolution
    """

    def pos_tag(self, text: str) -> list:                   # (1)
        tokens = word_tokenize(text.lower())
        return nltk.pos_tag(tokens)

    def parse_noun_phrases(self, text: str) -> list:        # (2)
        tagged  = self.pos_tag(text)
        grammar = "NP: {<DT>?<JJ>*<NN>}"
        parser  = nltk.RegexpParser(grammar)
        tree    = parser.parse(tagged)
        return [
            ' '.join(w for w, _ in subtree.leaves())
            for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP')
        ]

    def resolve_coreferences(self, text: str) -> str:       # (3)
        """
        Stub. To enable:
          pip install spacy && python -m spacy download en_core_web_sm
          pip install coreferee && python -m coreferee install en
        Then:
          import spacy
          nlp = spacy.load('en_core_web_sm')
          nlp.add_pipe('coreferee')
          doc = nlp(text)
          # resolve manually via doc._.coref_chains
        """
        return text