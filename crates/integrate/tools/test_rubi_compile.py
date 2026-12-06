import unittest
from types import SimpleNamespace

from rubi_compile import Unsupported, compile_rule


def node(head, *args):
    return ("call", head, args)


X = ("name", "x")
ONE = ("integer", 1)
TWO = ("integer", 2)


class LoweringTests(unittest.TestCase):
    def test_exact_affine_exponential_specialization(self):
        rule = SimpleNamespace(
            line=25,
            lhs=node(
                "Int",
                node(
                    "Power",
                    ("blank", "F", False, None),
                    node(
                        "Plus",
                        ("blank", "a", True, None),
                        node(
                            "Times",
                            ("blank", "b", True, None),
                            ("blank", "x", False, None),
                        ),
                    ),
                ),
                ("blank", "x", False, "Symbol"),
            ),
            rhs=node(
                "Divide",
                node(
                    "Power",
                    ("name", "F"),
                    node("Plus", ("name", "a"), node("Times", ("name", "b"), X)),
                ),
                node("Times", ("name", "b"), node("Log", ("name", "F"))),
            ),
            guard=node(
                "And",
                node(
                    "FreeQ",
                    node("List", ("name", "F"), ("name", "a"), ("name", "b")),
                    X,
                ),
                node("Not", node("TrueQ", ("name", "$UseGamma"))),
            ),
        )
        emitted = "\n".join(
            compile_rule(rule, "2.1", 105, {"F": "E", "$UseGamma": "False"})
        )
        self.assertIn('"rubi-2.1-25"', emitted)
        self.assertIn('call("exp", add([Pattern::opt_add_term("a"),', emitted)
        self.assertIn('Pattern::opt_mul_factor("b")', emitted)
        self.assertIn("rational_parameters(&[p0, p1])?", emitted)
        self.assertNotIn("TrueQ", emitted)

    def test_recursive_linear_combination_has_separate_requests(self):
        rule = SimpleNamespace(
            line=10,
            lhs=node(
                "Int",
                node("Sin", ("blank", "x", False, None)),
                ("blank", "x", False, "Symbol"),
            ),
            rhs=node(
                "Subtract",
                X,
                node("Divide", node("Int", node("Cos", X), X), TWO),
            ),
            guard=None,
        )
        emitted = "\n".join(compile_rule(rule, "4.1", 115))
        self.assertIn("RulePlan::new(input.x())", emitted)
        self.assertIn(".with_integral(constant_weight(input, ", emitted)
        self.assertIn('unary("cos", input.x())', emitted)

    def test_unsupported_guard_fails_closed(self):
        rule = SimpleNamespace(
            line=10,
            lhs=node(
                "Int",
                node("Sin", ("blank", "x", False, None)),
                ("blank", "x", False, "Symbol"),
            ),
            rhs=ONE,
            guard=node("UnimplementedQ", X),
        )
        with self.assertRaisesRegex(Unsupported, "UnimplementedQ"):
            compile_rule(rule, "4.1", 105)


if __name__ == "__main__":
    unittest.main()
