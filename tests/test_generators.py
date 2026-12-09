import time
import threading
from functools import partial
from collections import deque

import pytest

import psycopg
from psycopg import pq, waiting
from psycopg.conninfo import conninfo_to_dict, make_conninfo


def test_connect_operationalerror_pgconn(generators, dsn, monkeypatch):
    """Check that when generators.connect_poll() fails, the resulting
    OperationalError has a pgconn attribute set with needs_password.
    """
    pgconn = psycopg.generators.connect_start(dsn)
    waiting.wait_conn(generators.connect_poll(pgconn))

    if not pgconn.used_password:
        pytest.skip("test connection needs no password")

    with monkeypatch.context() as m:
        try:
            m.delenv("PGPASSWORD", raising=True)
        except KeyError:
            info = conninfo_to_dict(dsn)
            del info["password"]  # should not raise per check above.
            dsn = make_conninfo("", **info)

        pgconn = psycopg.generators.connect_start(dsn)
        with pytest.raises(
            psycopg.OperationalError, match="connection failed:"
        ) as excinfo:
            waiting.wait_conn(generators.connect_poll(pgconn))

    expgconn = excinfo.value.pgconn
    assert expgconn is not None
    assert expgconn.needs_password
    assert b"fe_sendauth: no password supplied" in expgconn.error_message
    assert expgconn.status == pq.ConnStatus.BAD.value
    assert expgconn.transaction_status == pq.TransactionStatus.UNKNOWN.value
    assert expgconn.pipeline_status == pq.PipelineStatus.OFF.value
    with pytest.raises(psycopg.OperationalError, match="connection is closed"):
        expgconn.exec_(b"select 1")


def test_connect_abandoned(proxy, generators):
    # A connection generator abandoned (e.g. for a timeout) closes the
    # connection at once.
    with proxy.deaf_listen():
        pgconn = psycopg.generators.connect_start(proxy.client_dsn)
        gen = generators.connect_poll(pgconn)
        next(gen)
        gen.close()
    assert pgconn.status == pq.ConnStatus.BAD


@pytest.mark.slow
@pytest.mark.libpq(">= 17")
def test_cancel(pgconn, generators):
    pgconn.send_query_params(b"SELECT pg_sleep($1)", [b"180"])
    # make sure the query is running before cancelling
    # polling pg_stat_activity is overkilling and cannot work on CRDB
    time.sleep(0.5)
    cancel_conn = pgconn.cancel_conn()
    assert cancel_conn.status != pq.ConnStatus.BAD
    cancel_conn.start()
    gen = generators.cancel(cancel_conn)
    waiting.wait_conn(gen)
    assert cancel_conn.status == pq.ConnStatus.OK

    res = pgconn.get_result()
    assert res is not None
    assert res.status == pq.ExecStatus.FATAL_ERROR
    assert res.error_field(pq.DiagnosticField.SQLSTATE) == b"57014"
    while pgconn.is_busy():
        pgconn.consume_input()


only_c = pytest.mark.skipif("psycopg.pq.__impl__ == 'python'", reason="C only")
fetch_waitfns = ["wait_c", "wait_selector"]


@only_c
@pytest.mark.parametrize("waitfn", fetch_waitfns)
@pytest.mark.parametrize("nqueries", [1, 2, 16, 17, 40])
def test_flush_and_fetch(pgconn, generators, waitfn, nqueries):
    pgconn.send_query(";".join(f"select {i}" for i in range(nqueries)).encode())
    gen = generators.flush_and_fetch_c(pgconn)
    results = getattr(waiting, waitfn)(gen, pgconn.socket)
    assert [res.status for res in results] == [pq.ExecStatus.TUPLES_OK] * nqueries
    assert [res.get_value(0, 0) for res in results] == [
        str(i).encode() for i in range(nqueries)
    ]


@only_c
@pytest.mark.parametrize("waitfn", fetch_waitfns)
def test_flush_and_fetch_error(pgconn, generators, waitfn):
    pgconn.send_query(b"select 1; select 1 / 0; select 2")
    gen = generators.flush_and_fetch_c(pgconn)
    results = getattr(waiting, waitfn)(gen, pgconn.socket)
    assert [res.status for res in results] == [
        pq.ExecStatus.TUPLES_OK,
        pq.ExecStatus.FATAL_ERROR,
    ]


@only_c
def test_flush_and_fetch_large_query(pgconn, generators):
    pgconn.nonblocking = 1
    data = b"x" * (16 * 1024 * 1024)
    pgconn.send_query_params(b"select length($1)", [data])
    results = waiting.wait_c(generators.flush_and_fetch_c(pgconn), pgconn.socket)
    assert results[0].get_value(0, 0) == str(len(data)).encode()


@only_c
def test_flush_and_fetch_copy(pgconn, generators):
    pgconn.send_query(b"copy (select 1) to stdout")
    results = waiting.wait_c(generators.flush_and_fetch_c(pgconn), pgconn.socket)
    assert [res.status for res in results] == [pq.ExecStatus.COPY_OUT]


@only_c
@pytest.mark.slow
def test_flush_and_fetch_interval(pgconn, generators):
    pgconn.send_query(b"select pg_sleep(0.5)")
    gen = generators.flush_and_fetch_c(pgconn, interval=0.05)
    waits = []
    with pytest.raises(StopIteration) as ex:
        waits.append(gen.send(None))
        while True:
            waits.append(gen.send(waiting.Ready.W))

    # The generator only yields to let the wait function check for signals.
    assert set(waits) == {waiting.Wait.RW}
    assert 3 <= len(waits) <= 11
    assert ex.value.value[0].status == pq.ExecStatus.TUPLES_OK


@only_c
@pytest.mark.crdb_skip("notify")
def test_flush_and_fetch_notify(pgconn, generators, conn):
    notifies: list[pq.PGnotify] = []
    pgconn.notify_handler = notifies.append
    pgconn.send_query(b"listen test_flush_and_fetch")
    waiting.wait_c(generators.flush_and_fetch_c(pgconn), pgconn.socket)

    conn.autocommit = True
    conn.execute("notify test_flush_and_fetch, 'hello'")
    time.sleep(0.1)

    pgconn.send_query(b"select 1")
    results = waiting.wait_c(generators.flush_and_fetch_c(pgconn), pgconn.socket)
    assert results[0].status == pq.ExecStatus.TUPLES_OK
    assert [(n.relname, n.extra) for n in notifies] == [
        (b"test_flush_and_fetch", b"hello")
    ]


@only_c
def test_flush_and_fetch_closed(pgconn, generators):
    pgconn.send_query(b"select 1")
    gen = generators.flush_and_fetch_c(pgconn)
    pgconn.finish()
    with pytest.raises(psycopg.OperationalError, match="connection is closed"):
        waiting.wait_c(gen, 0)


@pytest.mark.slow
@pytest.mark.crdb_skip("pg_terminate_backend")
@pytest.mark.parametrize("genname", ["execute", "flush_and_fetch_c"])
def test_flush_and_fetch_terminated(pgconn, generators, conn, genname):
    # The error received before the server closed the connection is returned
    # as a result, rather than the failure to read from the socket. See #988.
    if not hasattr(generators, genname):
        pytest.skip(f"{genname} not available")
    conn.autocommit = True
    pgconn.send_query(b"select pg_sleep(10)")
    gen = getattr(generators, genname)(pgconn)
    timer = threading.Timer(
        0.2, conn.execute, ["select pg_terminate_backend(%s)", [pgconn.backend_pid]]
    )
    timer.start()
    try:
        results = waiting.wait(gen, pgconn.socket, interval=0.1)
    finally:
        timer.join()
    assert results[-1].status == pq.ExecStatus.FATAL_ERROR
    assert results[-1].error_field(pq.DiagnosticField.SQLSTATE) == b"57P01"


@pytest.fixture
def pipeline(pgconn):
    nb, pgconn.nonblocking = pgconn.nonblocking, True
    assert pgconn.nonblocking
    pgconn.enter_pipeline_mode()
    yield
    if pgconn.pipeline_status:
        pgconn.exit_pipeline_mode()
    pgconn.nonblocking = nb


def _run_pipeline_communicate(pgconn, generators, commands, expected_statuses):
    actual_statuses: list[pq.ExecStatus] = []
    while len(actual_statuses) != len(expected_statuses):
        if commands:
            gen = generators.pipeline_communicate(pgconn, commands)
            results = waiting.wait(gen, pgconn.socket)
            for (result,) in results:
                actual_statuses.append(result.status)
        else:
            gen = generators.fetch_many(pgconn)
            results = waiting.wait(gen, pgconn.socket)
            for result in results:
                actual_statuses.append(result.status)

    assert actual_statuses == expected_statuses


@pytest.mark.pipeline
def test_pipeline_communicate_multi_pipeline(pgconn, pipeline, generators):
    commands = deque(
        [
            partial(pgconn.send_query_params, b"select 1", None),
            pgconn.pipeline_sync,
            partial(pgconn.send_query_params, b"select 2", None),
            pgconn.pipeline_sync,
        ]
    )
    expected_statuses = [
        pq.ExecStatus.TUPLES_OK,
        pq.ExecStatus.PIPELINE_SYNC,
        pq.ExecStatus.TUPLES_OK,
        pq.ExecStatus.PIPELINE_SYNC,
    ]
    _run_pipeline_communicate(pgconn, generators, commands, expected_statuses)


@pytest.mark.pipeline
def test_pipeline_communicate_no_sync(pgconn, pipeline, generators):
    numqueries = 10
    commands = deque(
        [partial(pgconn.send_query_params, b"select repeat('xyzxz', 12)", None)]
        * numqueries
        + [pgconn.send_flush_request]
    )
    expected_statuses = [pq.ExecStatus.TUPLES_OK] * numqueries
    _run_pipeline_communicate(pgconn, generators, commands, expected_statuses)


@pytest.fixture
def pipeline_demo(pgconn):
    assert pgconn.pipeline_status == 0
    res = pgconn.exec_(b"DROP TABLE IF EXISTS pg_pipeline")
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    res = pgconn.exec_(
        b"CREATE UNLOGGED TABLE pg_pipeline(" b" id serial primary key, itemno integer)"
    )
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    yield "pg_pipeline"
    res = pgconn.exec_(b"DROP TABLE IF EXISTS pg_pipeline")
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message


# TODOCRDB: 1 doesn't get rolled back. Open a ticket?
@pytest.mark.pipeline
@pytest.mark.crdb("skip", reason="pipeline aborted")
def test_pipeline_communicate_abort(pgconn, pipeline_demo, pipeline, generators):
    insert_sql = b"insert into pg_pipeline(itemno) values ($1)"
    commands = deque(
        [
            partial(pgconn.send_query_params, insert_sql, [b"1"]),
            partial(pgconn.send_query_params, b"select no_such_function(1)", None),
            partial(pgconn.send_query_params, insert_sql, [b"2"]),
            pgconn.pipeline_sync,
            partial(pgconn.send_query_params, insert_sql, [b"3"]),
            pgconn.pipeline_sync,
        ]
    )
    expected_statuses = [
        pq.ExecStatus.COMMAND_OK,
        pq.ExecStatus.FATAL_ERROR,
        pq.ExecStatus.PIPELINE_ABORTED,
        pq.ExecStatus.PIPELINE_SYNC,
        pq.ExecStatus.COMMAND_OK,
        pq.ExecStatus.PIPELINE_SYNC,
    ]
    _run_pipeline_communicate(pgconn, generators, commands, expected_statuses)
    pgconn.exit_pipeline_mode()
    res = pgconn.exec_(b"select itemno from pg_pipeline order by itemno")
    assert res.ntuples == 1
    assert res.get_value(0, 0) == b"3"


@pytest.fixture
def pipeline_uniqviol(pgconn):
    try:
        psycopg.capabilities.has_pipeline(check=True)
    except psycopg.NotSupportedError as ex:
        pytest.skip(str(ex))
    assert pgconn.pipeline_status == 0
    res = pgconn.exec_(b"DROP TABLE IF EXISTS pg_pipeline_uniqviol")
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    res = pgconn.exec_(
        b"CREATE UNLOGGED TABLE pg_pipeline_uniqviol("
        b" id bigint primary key, idata bigint)"
    )
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    res = pgconn.exec_(b"BEGIN")
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    res = pgconn.prepare(
        b"insertion",
        b"insert into pg_pipeline_uniqviol values ($1, $2) returning id",
    )
    assert res.status == pq.ExecStatus.COMMAND_OK, res.error_message
    return "pg_pipeline_uniqviol"


def test_pipeline_communicate_uniqviol(pgconn, pipeline_uniqviol, pipeline, generators):
    commands = deque(
        [
            partial(pgconn.send_query_prepared, b"insertion", [b"1", b"2"]),
            partial(pgconn.send_query_prepared, b"insertion", [b"2", b"2"]),
            partial(pgconn.send_query_prepared, b"insertion", [b"1", b"2"]),
            partial(pgconn.send_query_prepared, b"insertion", [b"3", b"2"]),
            partial(pgconn.send_query_prepared, b"insertion", [b"4", b"2"]),
            partial(pgconn.send_query_params, b"commit", None),
        ]
    )
    expected_statuses = [
        pq.ExecStatus.TUPLES_OK,
        pq.ExecStatus.TUPLES_OK,
        pq.ExecStatus.FATAL_ERROR,
        pq.ExecStatus.PIPELINE_ABORTED,
        pq.ExecStatus.PIPELINE_ABORTED,
        pq.ExecStatus.PIPELINE_ABORTED,
    ]
    _run_pipeline_communicate(pgconn, generators, commands, expected_statuses)
