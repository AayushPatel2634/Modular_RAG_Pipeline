import importlib


def test_advanced_rag_module_import_does_not_run_example_code():
    module = importlib.import_module("src.pipelines.advanced_rag")
    assert hasattr(module, "rag_advanced")
