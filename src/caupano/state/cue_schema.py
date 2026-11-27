"""v6.2 execution semantics, with precise tagged-union and group-reference errors.

No coordinate, category, identity, support or object-count rules are changed.
Never repair a reference or location by guessing its intended value."""

from jsonschema import Draft202012Validator

import caupano.state.json_schema as json_schema


def wire(value, schema):
    def describe(error, prefix=()):
        path = prefix + tuple(error.absolute_path)
        if error.validator == "oneOf" and isinstance(error.instance, dict):
            mode = error.instance.get("mode")
            branches = [
                s
                for s in error.schema["oneOf"]
                if s.get("properties", {}).get("mode", {}).get("const") == mode
            ]
            if len(branches) == 1:
                for child in Draft202012Validator(branches[0]).iter_errors(error.instance):
                    yield from describe(child, path)
                return
        location = "$" + "".join("[" + str(p) + "]" if isinstance(p, int) else "." + p for p in path)
        yield location + ": " + error.message

    errors = [
        message for error in Draft202012Validator(schema).iter_errors(value) for message in describe(error)
    ]
    if errors:
        raise ValueError("\n".join(errors))
    return json_schema.wire(value, schema)  # Includes the original finite-number check.
