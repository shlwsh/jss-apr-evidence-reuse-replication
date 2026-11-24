import unittest
from experiments.runner.native_lookup import negative_lookup_patterns, is_negative_lookup_output


class NativeLookupTests(unittest.TestCase):
    def test_repeated_readonly_grep_is_a_negative_fact(self):
        command = 'cd /testbed && grep -n "get_prep_value" django/db/models/fields/related.py; echo "exit=$?"; grep -n "def get_prep_value" django/db/models/fields/related.py; echo "exit2=$?"'
        self.assertEqual(negative_lookup_patterns(command), ["def get_prep_value", "get_prep_value"])
        self.assertTrue(is_negative_lookup_output("exit=1\nexit2=1\n"))
        self.assertFalse(is_negative_lookup_output("12: def method():\n"))

    def test_mutating_or_ambiguous_shell_never_routes(self):
        for command in ('grep x x.py; rm x.py', 'grep x x.py | tee file', 'grep x x.py > file',
                        'grep -f patterns.txt file', 'grep "$(pwd)" file', 'grep x ../../private'):
            self.assertEqual(negative_lookup_patterns(command), [], command)
