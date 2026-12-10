import pytest

from rag_bot.loader import LoadError, load_documents


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_files_in_sorted_order_with_relative_paths(tmp_path):
    write(tmp_path / "b.txt", "second")
    write(tmp_path / "a.txt", "first")
    write(tmp_path / "guides" / "c.txt", "third")

    documents = load_documents(tmp_path)

    assert [doc.source for doc in documents] == [
        "a.txt",
        "b.txt",
        "guides/c.txt",
    ]
    assert [doc.text for doc in documents] == ["first", "second", "third"]


def test_loads_a_single_file(tmp_path):
    file = write(tmp_path / "only.txt", "hello world")

    documents = load_documents(file)

    assert [(doc.source, doc.text) for doc in documents] == [
        ("only.txt", "hello world")
    ]


def test_missing_path_gives_readable_error(tmp_path):
    with pytest.raises(LoadError, match="does not exist"):
        load_documents(tmp_path / "missing")


def test_non_text_file_gives_readable_error(tmp_path):
    file = write(tmp_path / "notes.md", "# notes")

    with pytest.raises(LoadError, match=r"expected a \.txt file"):
        load_documents(file)


def test_folder_without_text_files_gives_readable_error(tmp_path):
    write(tmp_path / "notes.md", "# notes")

    with pytest.raises(LoadError, match="no usable documents"):
        load_documents(tmp_path)


def test_blank_files_are_not_usable(tmp_path):
    write(tmp_path / "blank.txt", "  \n\n")

    with pytest.raises(LoadError, match="no usable documents"):
        load_documents(tmp_path)


def test_blank_files_are_skipped_when_others_exist(tmp_path):
    write(tmp_path / "blank.txt", "  \n")
    write(tmp_path / "real.txt", "real text")

    documents = load_documents(tmp_path)

    assert [doc.source for doc in documents] == ["real.txt"]


def test_invalid_utf8_gives_readable_error(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"not \xff utf-8")

    with pytest.raises(LoadError, match="UTF-8") as excinfo:
        load_documents(bad)

    assert "bad.txt" in str(excinfo.value)
