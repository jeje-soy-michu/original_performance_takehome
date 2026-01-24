import unittest

from compiler import Compiler

class TestCompiler(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()

    def test_independent_add(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 1, 1, 1)),
        ]

        actual = self.compiler.compile(input_instructions)

        self.assertEqual(len(actual), 1)
        expected = {"alu": [("+", 0, 0, 0), ("+", 1, 1, 1)]}
        self.assertEqual(actual[0], expected)

    def test_add_rar(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 2)),
            ("alu", ("+", 1, 1, 2)),
        ]

        actual = self.compiler.compile(input_instructions)

        self.assertEqual(len(actual), 1)
        expected = [
            {"alu": [("+", 0, 0, 2), ("+", 1, 1, 2)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_raw(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 1, 1, 0)),
        ]

        actual = self.compiler.compile(input_instructions)

        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 0, 0, 0)]},
            {"alu": [("+", 1, 1, 0)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_war(self):
        input_instructions = [
            ("alu", ("+", 1, 0, 0)),
            ("alu", ("+", 0, 0, 0)),
        ]

        actual = self.compiler.compile(input_instructions)

        self.assertEqual(len(actual), 1)
        expected = [
            {"alu": [("+", 1, 0, 0), ("+", 0, 0, 0)]},
        ]
        self.assertEqual(actual, expected)

    def test_add_waw(self):
        input_instructions = [
            ("alu", ("+", 0, 0, 0)),
            ("alu", ("+", 0, 1, 1)),
        ]

        actual = self.compiler.compile(input_instructions)

        self.assertEqual(len(actual), 2)
        expected = [
            {"alu": [("+", 0, 0, 0)]},
            {"alu": [("+", 0, 1, 1)]},
        ]
        self.assertEqual(actual, expected)

