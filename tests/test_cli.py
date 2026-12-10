from rag_bot.cli import main


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_chunk_command_prints_stable_ids_in_order(tmp_path, capsys):
    write(tmp_path / "b.txt", "three four")
    write(tmp_path / "a.txt", "one two")

    exit_code = main(
        ["chunk", str(tmp_path), "--chunk-words", "2", "--overlap-words", "0"]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[a.txt#1]\none two\n" in out
    assert "[b.txt#1]\nthree four\n" in out
    assert out.index("[a.txt#1]") < out.index("[b.txt#1]")


def test_chunk_command_accepts_a_single_file(tmp_path, capsys):
    file = write(tmp_path / "notes.txt", "hello there world")

    exit_code = main(
        [
            "chunk",
            str(file),
            "--chunk-words",
            "2",
            "--overlap-words",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[notes.txt#1]\nhello there\n" in out
    assert "[notes.txt#2]\nworld\n" in out


def test_chunk_command_missing_path_is_a_readable_error(tmp_path, capsys):
    exit_code = main(["chunk", str(tmp_path / "missing")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err
    assert "does not exist" in captured.err
    assert captured.out == ""


def test_chunk_command_bad_settings_are_a_readable_error(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two three")

    exit_code = main(
        ["chunk", str(tmp_path), "--chunk-words", "2", "--overlap-words", "2"]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "must be smaller than" in captured.err


def test_chunk_command_no_documents_is_a_readable_error(tmp_path, capsys):
    exit_code = main(["chunk", str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "no usable documents" in captured.err
