"""Report JSON field paths for invalid model responses."""

from jsonschema import Draft202012Validator

import caupano.state.json_schema as json_schema


def wire(value, schema):
    errors = [json_schema.describe_error(error) for error in Draft202012Validator(schema).iter_errors(value)]
    if errors:
        raise ValueError("\n".join(errors))
    return json_schema.require_finite(value)
