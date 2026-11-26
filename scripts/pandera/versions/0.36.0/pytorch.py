"""Learn pandera PyTorch in Y minutes.

Module: pandera 0.36.0
Part:   PyTorch (pandera.tensordict)

pandera.tensordict validates tensordict TensorDict objects and tensorclass
objects: collections of PyTorch tensors with a common batch size. A schema
checks the keys, the tensor data types and shapes, and the values. Use it at
the input of a training or inference step.

Install:
    pip install pandera==0.36.0
    pip install torch==2.15.0 tensordict==0.15.6 numpy==2.5.5 pyyaml==6.0.3
    # The CPU build of torch: add --index-url https://download.pytorch.org/whl/cpu
"""

import tempfile
from pathlib import Path

import pandera.tensordict as pa
import torch
from pandera.api.checks import Check
from pandera.config import ValidationDepth, ValidationScope
from pandera.engines import tensordict_engine
from pandera.schema_inference.tensordict import infer_schema
from pandera.typing import TensorDict as TypedTensorDict
from tensordict import TensorDict, tensorclass

batch = TensorDict(
    {
        "observation": torch.zeros(4, 3),
        "action": torch.tensor([0, 1, 2, 1]),
        "reward": torch.tensor([0.5, 1.0, 0.0, 2.0]),
    },
    batch_size=[4],
)

####################################################
## 1. TensorDictSchema and Tensor
####################################################

# pandera.tensordict does not export Check in 0.36.0. Import it from
# pandera.api.checks.
# keys maps each key to a Tensor component. Tensor has dtype, shape, checks,
# nullable, coerce, and required. None in a shape matches each size.
schema = pa.TensorDictSchema(
    keys={
        "observation": pa.Tensor(dtype=torch.float32, shape=(None, 3)),
        "action": pa.Tensor(
            dtype=torch.int64,
            shape=(None,),
            checks=Check.isin([0, 1, 2]),
        ),
        "reward": pa.Tensor(dtype=torch.float32, checks=Check.ge(0.0)),
    },
    batch_size=(None,),
    name="rl_batch",
)
schema.validate(batch).batch_size  # => torch.Size([4])
sorted(schema.keys)  # => ['action', 'observation', 'reward']

# A wrong data type raises SchemaError.
bad_type = batch.clone()
bad_type["observation"] = torch.zeros(4, 3, dtype=torch.float64)
try:
    schema.validate(bad_type)
except pa.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.WRONG_DATATYPE: 'wrong_dtype'>

# The failure cases give the index of each failed value.
negative = batch.clone()
negative["reward"] = torch.tensor([0.5, -1.0, 0.0, -2.0])
try:
    schema.validate(negative)
except pa.SchemaError as error:
    error.failure_cases["index"]  # => [1, 3]

# lazy=True collects all the errors.
try:
    schema.validate(bad_type.update({"reward": -batch["reward"] - 1}), lazy=True)
except pa.SchemaErrors as errors:
    len(errors.schema_errors)  # => 2

####################################################
## 2. Coercion, nested keys, and tensorclass
####################################################

# coerce=True converts the tensors to the data types of the schema.
coercing = pa.TensorDictSchema(
    keys={"observation": pa.Tensor(dtype=torch.float32)},
    coerce=True,
)
coercing.validate(bad_type)["observation"].dtype  # => torch.float32

# A key can be a tuple, for a nested TensorDict.
nested = TensorDict(
    {"next": TensorDict({"reward": torch.ones(4)}, batch_size=[4])},
    batch_size=[4],
)
nested_schema = pa.TensorDictSchema(
    keys={("next", "reward"): pa.Tensor(dtype=torch.float32)},
)
nested_schema.validate(nested)["next", "reward"].shape  # => torch.Size([4])


# The schema also validates a tensorclass object.
@tensorclass
class Step:
    observation: torch.Tensor
    reward: torch.Tensor


# The tensorclass type hints do not list batch_size. mypy needs the ignore.
step = Step(observation=torch.zeros(2, 3), reward=torch.ones(2), batch_size=[2])  # type: ignore[call-arg]
step_schema = pa.TensorDictSchema(
    keys={
        "observation": pa.Tensor(dtype=torch.float32),
        "reward": pa.Tensor(dtype=torch.float32),
    },
    batch_size=(2,),
)
type(step_schema.validate(step)).__name__  # => 'Step'

####################################################
## 3. TensorDictModel
####################################################


# The annotations are torch data types. Field() takes shape, the built-in
# checks, no_nan, and no_inf. Config sets batch_size and the other options.
# For mypy, a torch data type is not a type. Thus each annotation needs an
# ignore comment.
class RLBatch(pa.TensorDictModel):
    observation: torch.float32 = pa.Field(shape=(None, 3), no_nan=True)  # type: ignore[valid-type]
    action: torch.int64 = pa.Field(isin=[0, 1, 2])  # type: ignore[valid-type]
    reward: torch.float32 = pa.Field(ge=0.0, no_inf=True)  # type: ignore[valid-type]

    class Config:
        batch_size = (None,)


RLBatch.validate(batch).batch_size  # => torch.Size([4])
RLBatch.to_schema().batch_size  # => (None,)

# pandera.typing.TensorDict[Model] is the type hint for check_types.
TypedTensorDict  # => <class 'pandera.typing.tensordict.TensorDict'>

####################################################
## 4. Inference, IO, and data types
####################################################

# infer_schema() makes a draft schema from a TensorDict.
inferred = infer_schema(batch)
inferred.batch_size  # => (4,)
inferred.keys["action"].dtype  # => DataType(torch.int64)

# to_yaml(), from_yaml(), to_json(), and from_json() save the schema.
yaml_text = pa.to_yaml(schema)
yaml_text.splitlines()[0]  # => 'schema_type: tensordict'
# from_yaml(), from_json(), save(), and load() have no type hints. mypy needs
# the ignore comments.
from_yaml = pa.from_yaml(yaml_text)  # type: ignore[no-untyped-call]
from_yaml.batch_size  # => (None,)
restored = pa.from_json(pa.to_json(schema))  # type: ignore[no-untyped-call]
sorted(restored.keys)  # => ['action', 'observation', 'reward']

# In 0.36.0, the name of the schema is not saved.
restored.name is None  # => True

# save() writes a TensorDict and its schema to one file. load() reads the
# file and validates the data. Since 0.36.0, load() reads only tensors and
# plain data (torch.load with weights_only=True), for security
# (GHSA-vpwq-239f-3cf7).
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "batch.pt"
    pa.save(schema, batch, path)  # type: ignore[no-untyped-call]
    loaded = pa.load(path)  # type: ignore[no-untyped-call]
    loaded.batch_size  # => torch.Size([4])

# DataType (also pandera.tensordict.DataType) wraps a torch data type.
# The tensordict engine maps the types.
tensordict_engine.DataType(torch.float16)  # => DataType(torch.float16)
tensordict_engine.Engine.dtype(torch.int8)  # => DataType(torch.int8)

# The validation depth works as with the other backends (see configuration.py).
(ValidationDepth.DATA_ONLY.value, ValidationScope.SCHEMA.value)  # => ('DATA_ONLY',
#     'schema')

####################################################
## 5. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/pytorch.html
# - PyTorch guide: https://pandera.readthedocs.io/en/v0.36.0/pytorch_guide/index.html
# - Security fix (GHSA-vpwq-239f-3cf7): https://github.com/pandera-dev/pandera/pull/2627
