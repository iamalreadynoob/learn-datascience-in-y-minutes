"""Learn sklearn.feature_extraction.text in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.feature_extraction.text

sklearn.feature_extraction.text changes text documents into number matrices.
CountVectorizer counts the words (bag of words). TfidfVectorizer gives less
weight to the words that are in many documents. HashingVectorizer needs no
vocabulary and works for very large data.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    HashingVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
    strip_accents_ascii,
    strip_accents_unicode,
    strip_tags,
)

docs = [
    "The cat sat on the mat.",
    "The dog sat on the log.",
    "Cats and dogs!",
]

####################################################
## 1. CountVectorizer
####################################################

# fit() learns the vocabulary. transform() counts each word in each document.
# The default makes the text lowercase and keeps words of 2 or more letters.
counter = CountVectorizer()
counts = counter.fit_transform(docs)
counts.shape  # => (3, 10)
counter.get_feature_names_out()  # =>
# array(['and', 'cat', 'cats', 'dog', 'dogs', 'log', 'mat', 'on', 'sat',
#        'the'], dtype=object)
counts.toarray()  # => array([[0, 1, 0, 0, 0, 0, 1, 1, 1, 2],
#                             [0, 0, 0, 1, 0, 1, 0, 1, 1, 2],
#                             [1, 0, 1, 0, 1, 0, 0, 0, 0, 0]])

# vocabulary_ maps each word to its column.
counter.vocabulary_["sat"]  # => 8

# Words that fit() did not see are ignored.
counter.transform(["the bird sat"]).toarray()  # =>
# array([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1]])

# inverse_transform() gives the words of each document.
counter.inverse_transform(counter.transform(["the mat"]))[0]  # =>
# array(['mat', 'the'], dtype='<U4')

####################################################
## 2. Options of CountVectorizer
####################################################

# stop_words="english" removes common words.
english = CountVectorizer(stop_words="english").fit(docs)
list(english.get_feature_names_out())  # => ['cat', 'cats', 'dog', 'dogs', 'log', 'mat',
#      'sat']

# ngram_range=(1, 2) also counts pairs of words.
bigrams = CountVectorizer(ngram_range=(1, 2), stop_words="english").fit(docs)
list(bigrams.get_feature_names_out()[:4])  # => ['cat', 'cat sat', 'cats', 'cats dogs']

# min_df and max_df remove rare and frequent words.
# An int is a number of documents. A float is a fraction of documents.
list(CountVectorizer(min_df=2).fit(docs).get_feature_names_out())  # => ['on', 'sat',
#      'the']
rare = CountVectorizer(max_df=0.5).fit(docs)
list(rare.get_feature_names_out())  # => ['and', 'cat', 'cats', 'dog', 'dogs', 'log',
#                                        'mat']

# max_features keeps only the most frequent words.
top = CountVectorizer(max_features=3).fit(docs)
list(top.get_feature_names_out())  # => ['on', 'sat', 'the']

# binary=True gives 1 for each word that is there, not the count.
binary = CountVectorizer(binary=True)
binary.fit_transform(["the the the cat"]).toarray()  # => array([[1, 1]])

# analyzer="char" or "char_wb" uses character n-grams.
chars = CountVectorizer(analyzer="char_wb", ngram_range=(2, 2)).fit(["cat"])
chars.get_feature_names_out()  # => array([' c', 'at', 'ca', 't '], dtype=object)

# vocabulary gives a fixed vocabulary. Then fit() learns nothing.
fixed = CountVectorizer(vocabulary=["cat", "dog"])
fixed.transform(["cat dog dog"]).toarray()  # => array([[1, 2]])

# token_pattern, lowercase, strip_accents, preprocessor, and tokenizer change
# how the text becomes tokens. The build_* methods give these steps.
counter.build_preprocessor()("The CAT")  # => 'the cat'
counter.build_tokenizer()("the cat, the mat")  # => ['the', 'cat', 'the', 'mat']
counter.build_analyzer()("The cat sat")  # => ['the', 'cat', 'sat']
any_length_words = r"\b\w+\b"
case_analyzer = CountVectorizer(
    lowercase=False,
    token_pattern=any_length_words,
).build_analyzer()
case_analyzer("A Cat")  # => ['A', 'Cat']
accent_analyzer = CountVectorizer(strip_accents="unicode").build_analyzer()
accent_analyzer("café naïve")  # => ['cafe', 'naive']

# get_stop_words() gives the stop words. decode() reads bytes as text.
len(CountVectorizer(stop_words="english").get_stop_words())  # => 318
counter.decode(b"caf\xc3\xa9")  # => 'café'

####################################################
## 3. TF-IDF
####################################################

# TfidfVectorizer = CountVectorizer + TfidfTransformer. It has the same options.
# The words in many documents get a lower weight. Each row has unit L2 norm.
tfidf = TfidfVectorizer(stop_words="english")
weights = tfidf.fit_transform(docs)
weights.shape  # => (3, 7)
tfidf.idf_.round(2)  # => array([1.69, 1.69, 1.69, 1.69, 1.69, 1.69, 1.29])
weights.toarray()[0].round(2)  # => array([0.62, 0.  , 0.  , 0.  , 0.  , 0.62, 0.47])

# norm=None does not normalize the rows. sublinear_tf=True uses 1 + log(tf).
# smooth_idf=True (default) adds 1 to the document counts. use_idf=False
# gives only the term frequencies.
raw = TfidfVectorizer(norm=None, sublinear_tf=True, smooth_idf=False)
raw.fit_transform(["cat cat cat dog", "dog"]).toarray().round(2)  # =>
# array([[3.55, 1.  ],
#        [0.  , 1.  ]])

# TfidfVectorizer also has get_feature_names_out() and inverse_transform().
list(tfidf.get_feature_names_out()[:3])  # => ['cat', 'cats', 'dog']
tfidf.inverse_transform(tfidf.transform(["cats and dogs"]))[0]  # =>
# array(['cats', 'dogs'], dtype='<U4')

# TfidfTransformer changes a count matrix to TF-IDF.
transformer = TfidfTransformer()
tfidf_counts = transformer.fit_transform(counts)
tfidf_counts.toarray()[2, :5].round(2)  # => array([0.58, 0.  , 0.58, 0.  , 0.58])
transformer.idf_.shape  # => (10,)

####################################################
## 4. HashingVectorizer
####################################################

# HashingVectorizer hashes the words to n_features columns. It is stateless:
# fit() learns nothing, and it has no vocabulary.
hashing = HashingVectorizer(n_features=16, norm=None, alternate_sign=False)
hashed = hashing.transform(["the cat sat", "the cat"])
hashed.shape  # => (2, 16)
hashed.toarray().sum(axis=1)  # => array([3., 2.])

# partial_fit() and fit() do nothing. They are there for pipelines.
hashing.partial_fit(docs).fit_transform(docs).shape  # => (3, 16)

####################################################
## 5. Helper functions
####################################################

# strip_accents_unicode() removes accents from all Unicode letters.
strip_accents_unicode("café naïve")  # => 'cafe naive'

# strip_accents_ascii() also removes the letters that have no ASCII form.
strip_accents_ascii("café ß")  # => 'cafe '

# strip_tags() removes HTML tags.
strip_tags("<b>bold</b> text")  # => ' bold  text'

# ENGLISH_STOP_WORDS is a frozenset of English stop words.
"the" in ENGLISH_STOP_WORDS  # => True
len(ENGLISH_STOP_WORDS)  # => 318

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.feature_extraction.html#module-sklearn.feature_extraction.text
# - User guide: https://scikit-learn.org/1.9/modules/feature_extraction.html#text-feature-extraction
