"""Tests for workspace related methods and classes."""

import logging
import os
import tempfile
import unittest
from vot import get_logger
from vot.dataset.dummy import _generate
from vot.workspace.storage import Cache, LocalStorage

from vot.workspace import Workspace, NullStorage

class TestStacks(unittest.TestCase):
    """Tests for workspace related methods."""

    def test_void_storage(self):
        """Test if void storage works."""
       
        storage = NullStorage()

        with storage.write("test.data") as handle:
            handle.write("test")

        self.assertIsNone(storage.read("test.data"))

    def test_local_storage(self):
        """Test if local storage works."""
       
        with tempfile.TemporaryDirectory() as testdir:
            storage = LocalStorage(testdir)

            with storage.write("test.txt") as handle:
                handle.write("Test")

            self.assertTrue(storage.isdocument("test.txt"))

        # TODO: more tests

    def test_workspace_create(self):
        """Test if workspace creation works."""
       
        get_logger().setLevel(logging.WARN) # Disable progress bar

        default_config = dict(stack="tests/basic", registry=["./trackers.ini"])

        with tempfile.TemporaryDirectory() as testdir:
            sequences = os.path.join(testdir, "sequences")
            os.makedirs(sequences)
            with open(os.path.join(sequences, "list.txt"), "w") as sequence_list:
                sequence_list.write("dummy\n")
            _generate(os.path.join(sequences, "dummy"), length=1, size=(128, 128), objects=1)

            Workspace.initialize(testdir, default_config, download=True)
            workspace = Workspace.load(testdir)
            self.assertEqual(len(workspace.dataset), 1)

    def test_cache(self):
        """Test if local storage cache works."""
        
        with tempfile.TemporaryDirectory() as testdir:

            cache = Cache(LocalStorage(testdir))

            self.assertFalse("test" in cache)

            cache["test"] = 1

            self.assertTrue("test" in cache)

            self.assertTrue(cache["test"] == 1)

            del cache["test"]

            self.assertRaises(KeyError, lambda: cache["test"])
