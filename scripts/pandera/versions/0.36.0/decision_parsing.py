"""Learn pandera Decision Parsing in Y minutes.

Module: pandera 0.36.0
Part:   Decision Parsing (pandera.decisions)

New in 0.36.0. pandera.decisions fills a derived column by asking a decision
model a typed question, for example "which department?". The column type is
the set of allowed answers. MockProvider gives offline answers for tests.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
    # For the hosted TypeSafe models: pip install "pandera[decisions]==0.36.0"
"""

import enum
import tempfile
from pathlib import Path

import pandas as pd
import pandera.decisions as decisions
import pandera.pandas as pa


# The members of an Enum are the options. Their docstrings are the criteria.
class Department(str, enum.Enum):
    billing = "billing"
    """Payment, invoices or subscription issues."""
    technical = "technical"
    """Bugs, outages or integration problems."""
    sales = "sales"
    """Pricing, plans or account expansion."""


# An IntEnum is ordered. Score() asks for one of its levels.
class Frustration(enum.IntEnum):
    calm = 0
    """Calm, only states facts."""
    annoyed = 1
    """Frustrated but civil."""
    angry = 2
    """Very angry, strong language."""


tickets = pd.DataFrame(
    {
        "body": [
            "my card was declined",
            "the API is down",
            "what does the pro plan cost",
        ],
    },
)

####################################################
## 1. Declare decision columns
####################################################


# Use a question type as the parser of a ParsedField (see
# parsers_and_derived_columns.py). The description is the question.
# Choice() selects one option. Score() selects a level. Noul() answers yes
# or no.
class Triage(pa.DataFrameModel):
    body: str
    department: Department = pa.ParsedField(
        description="Which team should handle this ticket",
        parser=decisions.Choice(),
    )
    frustration: Frustration = pa.ParsedField(
        description="How frustrated the customer appears",
        parser=decisions.Score(),
    )
    is_urgent: bool = pa.ParsedField(
        description="The message conveys time-sensitivity",
        parser=decisions.Noul(threshold=0.5),
    )

    class Config:
        parser_source = "body"


####################################################
## 2. Providers
####################################################

# A provider answers the questions. There is no default provider. Without
# one, validate() raises DecisionsConfigError and calls no model.
decisions.get_provider() is None  # => True
try:
    Triage.validate(tickets)
except decisions.DecisionsConfigError:
    "no provider"  # => 'no provider'

# MockProvider gives answers from a hash of the input. The answers are not
# useful, but they are valid, stable, and free. Use it in tests and docs.
mock = decisions.MockProvider(seed=7)
with decisions.provider(mock):
    triaged = Triage.validate(tickets)
print(triaged)
# prints:
#                           body department frustration  is_urgent
# 0         my card was declined      sales           1      False
# 1              the API is down  technical           2      False
# 2  what does the pro plan cost    billing           1      False

# Columns with the same source share one request for each row.
mock.calls  # => 3

# set_provider() sets the provider for the full process. A string selects a
# registered provider, for example "typesafe:jev-1.13.0" or
# "ollaya:decider:2b". PANDERA_DECISIONS_PROVIDER is the environment variable.
decisions.set_provider(mock)
decisions.get_provider() is mock  # => True
decisions.set_provider(None)

####################################################
## 3. See the questions and the cost
####################################################

# questions() and plan() do not call a provider.
asked = decisions.questions(Triage)
list(asked)  # => ['department', 'frustration', 'is_urgent']
type(asked["department"]).__name__  # => 'Choice'
decisions.plan(Triage, tickets)  # => Plan(rows=3, batches=1, requests=3, questions=3,
#                                     estimated_input_tokens=14,
#                                     estimated_cost_usd=None)

# stats() reads the cost of a validation from the result.
run_stats = decisions.stats(triaged)
sorted(run_stats)  # => ['batches', 'cached', 'called', 'model_version', 'provider',
#                       'rows', 'seconds']
run_stats["called"], run_stats["provider"]  # => (3, 'mock:7')

# Decision is the answer type of a provider: a value and its confidence.
decisions.Decision(value="billing", confidence=0.9).confidence  # => 0.9

####################################################
## 4. Confidence and abstention
####################################################


# abstain_below=0.55 gives a null when the model is not sure. The column must
# be nullable. Confidence("department") reads the confidence of that column.
# It adds no request.
class Sure(pa.DataFrameModel):
    body: str
    department: Department = pa.ParsedField(
        description="Which team should handle this ticket",
        parser=decisions.Choice(abstain_below=0.55),
        nullable=True,
    )
    department_confidence: float = pa.ParsedField(
        parser=decisions.Confidence("department"),
    )

    class Config:
        parser_source = "body"


with decisions.provider(decisions.MockProvider(seed=1)):
    sure = Sure.validate(tickets)
sure["department_confidence"].round(2).tolist()  # => [0.9, 0.57, 0.69]

####################################################
## 5. Record and replay
####################################################

# RecordingProvider calls an inner provider and saves each answer in a
# cassette (a dict). ReplayProvider answers from the cassette, offline. An
# input that is not in the cassette raises an error.
recorder = decisions.RecordingProvider(decisions.MockProvider(seed=7))
with decisions.provider(recorder):
    Triage.validate(tickets)
# The id and the model_version must be the same as at recording time.
replay = decisions.ReplayProvider(
    recorder.cassette,
    id=recorder.id,
    model_version=recorder.model_version,
)
with decisions.provider(replay):
    replayed = Triage.validate(tickets)
replayed["department"].tolist() == triaged["department"].tolist()  # => True

####################################################
## 6. Caches
####################################################

# cache= keeps the answers. Use "memory", a "sqlite:///<path>" URL, a
# MemoryCache, an SQLiteCache, or each object with get() and set().
# The key includes the provider, the model version, the input, and the
# question.
with tempfile.TemporaryDirectory() as folder:
    # pandera deep-copies the columns. Thus give a URL, not an SQLiteCache.
    cache_url = f"sqlite:///{Path(folder) / 'answers.db'}"
    cached_choice = decisions.Choice("Which team?", cache=cache_url)
    cached_schema = pa.DataFrameSchema(
        {
            "body": pa.Column(str),
            "department": pa.ParsedColumn(
                Department,
                source="body",
                parser=cached_choice,
            ),
        },
    )
    counter = decisions.MockProvider()
    with decisions.provider(counter):
        cached_schema.validate(tickets)
        cached_schema.validate(tickets)
    counter.calls  # => 3

# MemoryCache and SQLiteCache are the cache classes. Use them in your own
# code, or give "memory" or the URL to the parser.
memory = decisions.MemoryCache()
type(memory).__name__  # => 'MemoryCache'
type(decisions.SQLiteCache(":memory:")).__name__  # => 'SQLiteCache'

####################################################
## 7. Semantic checks
####################################################

# Holds() is a Check. The model judges a statement about each row.
# min_probability is the lowest probability that passes. The mock answers
# are random, so here row 0 fails.
products = pd.DataFrame(
    {
        "name": ["Desk lamp", "Red chair"],
        "category": ["lighting", "lighting"],
        "description": ["A bright LED lamp.", "A soft chair."],
    },
)
coherent = decisions.Holds(
    "The description fits the category",
    context=["name", "category", "description"],
    min_probability=0.3,
)
semantic_schema = pa.DataFrameSchema(checks=coherent)
with decisions.provider(decisions.MockProvider()):
    try:
        semantic_schema.validate(products)
    except pa.errors.SchemaError as error:
        error.failure_cases["index"].unique().tolist()  # => [0]

# holds() returns a function that gives a boolean Series. Use it in a
# @pa.dataframe_check method.
fits = decisions.holds(
    "The description fits the category",
    context=["name", "category", "description"],
    min_probability=0.3,
)
with decisions.provider(decisions.MockProvider()):
    fits(products).tolist()  # => [False, True]

# PANDERA_DECISIONS_ENABLED=0 makes semantic checks pass with a warning.
decisions.enabled()  # => True

####################################################
## 8. Write and register a provider
####################################################

# A provider has id, model_version, compile(), decide(), and limits
# (see DecisionProvider). capabilities is optional.
isinstance(mock, decisions.DecisionProvider)  # => True

# ProviderCapabilities tells what a model can answer. ProviderLimits tells
# its rate limits. pandera checks the schema against them before a request.
small = decisions.ProviderCapabilities(max_options=2)
try:
    decisions.questions(Triage, provider=decisions.MockProvider(capabilities=small))
except decisions.ProviderCapabilityError as error:
    str(error)  # => "column 'department' offers 3 options, but provider 'mock:0'
    #                accepts at most 2 per question. Narrow the column's type, or use a
    #                model with a larger budget."
decisions.capabilities_of(mock).max_options  # => 255
decisions.ProviderLimits().max_concurrency  # => 16


# register_provider() makes a provider factory available by a name prefix.
def make_mock(model: str) -> decisions.MockProvider:
    return decisions.MockProvider(model_version=model)


decisions.register_provider("acme", make_mock)
with decisions.provider("acme:decider-2b") as acme:
    if acme is not None:
        acme.model_version  # => 'decider-2b'

# Question is the type alias of Noul, Choice, and Score.
decisions.Question  # => typing.Union[pandera.decisions.primitives.Noul,
#                        pandera.decisions.primitives.Choice,
#                        pandera.decisions.primitives.Score]

####################################################
## 9. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/decisions.html
# - Decision parsing guide: https://pandera.readthedocs.io/en/v0.36.0/decisions.html
# - Tutorial: https://pandera.readthedocs.io/en/v0.36.0/decision_parsing_tutorial.html
