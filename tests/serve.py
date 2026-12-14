#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Loopback tests of `tt-lab serve --fake` (standard library only).

Usage: python3 tests/serve.py TT_LAB --hf CHECKPOINT_DIR [--fuzz N]

Starts the server on a free port of 127.0.0.1, checks its routes, limits and connection handling over real sockets,
sends N mutated requests (--fuzz, default 2000) and checks it still answers, then stops it with SIGTERM and checks it
exits 0. Server and client must share a network namespace with loopback.
"""

import argparse
import http.client
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time


class Server:
    logs = []  # each server's stderr, printed only if a test fails

    def __init__(self, binary, model_args, extra=()):
        Server.logs.append(tempfile.TemporaryFile('w+'))
        self.process = subprocess.Popen([binary, 'serve', *model_args, '--fake', '--port', '0', *extra],
                                        stdout=subprocess.PIPE, stderr=Server.logs[-1], text=True)
        line = self.process.stdout.readline()
        if not line.startswith('serve: listening on 127.0.0.1:'):
            raise SystemExit(f'server did not start: {line!r}')
        self.port = int(line.rsplit(':', 1)[1])

    def stop(self):
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(timeout=30)
        if code != 0:
            raise SystemExit(f'server exited {code} on SIGTERM')

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    def raw(self, data, read=True):
        with socket.create_connection(('127.0.0.1', self.port), timeout=30) as s:
            s.sendall(data)
            if not read:
                return b''
            s.shutdown(socket.SHUT_WR)
            chunks = []
            while chunk := s.recv(65536):
                chunks.append(chunk)
            return b''.join(chunks)


def check(condition, message):
    if not condition:
        raise SystemExit('FAIL: ' + message)


def statuses(raw):
    return [int(code) for code in re.findall(rb'HTTP/1\.[01] (\d{3}) ', raw)]


def test_routes(server):
    status, body = server.request('GET', '/health')
    check(status == 200 and json.loads(body) == {'status': 'ok'}, 'health')
    status, body = server.request('GET', '/v1/models')
    models = json.loads(body)
    check(status == 200 and models['object'] == 'list' and models['data'][0]['object'] == 'model', 'models')
    check(server.request('GET', '/nowhere')[0] == 404, '404')
    check(server.request('POST', '/v1/models', body=b'{}')[0] == 405, '405')


def test_connections(server):
    # Keep-alive and pipelining: two requests in one send, two responses in order.
    raw = server.raw(b'GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n')
    check(statuses(raw) == [200, 200] and raw.count(b'"object":"list"') == 1, 'pipelined requests')
    check(statuses(server.raw(b'GET /health HTTP/1.0\r\n\r\n')) == [200], 'HTTP/1.0')
    check(b'Connection: close' in server.raw(b'GET /health HTTP/1.1\r\nConnection: close\r\n\r\n'), 'close')
    # Limits and refusals, each closing the connection.
    check(statuses(server.raw(b'GET /health HTTP/1.1\r\nX: ' + b'a' * 20000 + b'\r\n\r\n')) == [431], 'header limit')
    check(statuses(server.raw(b'POST /v1/models HTTP/1.1\r\nContent-Length: 9999999\r\n\r\n')) == [413], 'body limit')
    check(statuses(server.raw(b'POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n')) == [501], 'chunked')
    check(statuses(server.raw(b'NONSENSE\r\n\r\n')) == [400], 'request line')
    check(statuses(server.raw(b'GET / HTTP/1.1\r\nContent-Length: -1\r\n\r\n')) == [400], 'Content-Length')
    check(statuses(server.raw(b'GET / HTTP/1.1\r\nno colon\r\n\r\n')) == [400], 'header line')
    check(statuses(server.raw(b'G\xffT /health HTTP/1.1\r\n\r\n')) == [400], 'method not a token')
    check(statuses(server.raw(b'GET /h\xc3\xa9 HTTP/1.1\r\n\r\n')) == [400], 'target past ASCII')
    check(statuses(server.raw(b'GET /health HTTP/1.1\r\nHost : x\r\n\r\n')) == [400], 'space before the colon')
    check(statuses(server.raw(b'GET /health HTTP/1.1\r\nX-Note: \xff\r\n\r\n')) == [200], 'opaque field value')
    # A body that arrives in pieces, and Expect: 100-continue.
    with socket.create_connection(('127.0.0.1', server.port), timeout=30) as s:
        s.sendall(b'POST /v1/models HTTP/1.1\r\nContent-Length: 4\r\nExpect: 100-continue\r\n\r\n')
        check(s.recv(100).startswith(b'HTTP/1.1 100 Continue'), '100-continue')
        s.sendall(b'{}')
        time.sleep(0.05)
        s.sendall(b'{}')
        check(s.recv(1000).startswith(b'HTTP/1.1 405'), 'body in pieces')
    # One "100 Continue" a request, however long the client takes to send the body (the server wakes each second).
    with socket.create_connection(('127.0.0.1', server.port), timeout=30) as s:
        head = b'POST /v1/models HTTP/1.1\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n'
        s.sendall(head)
        time.sleep(2.5)
        s.sendall(b'{}' + head)
        time.sleep(1.5)
        s.sendall(b'{}')
        s.shutdown(socket.SHUT_WR)
        raw = b''
        while chunk := s.recv(65536):
            raw += chunk
        check(raw.count(b'100 Continue') == 2 and statuses(raw) == [100, 405, 100, 405], f'100-continue once: {raw!r}')
    # Clients that go away: mid-header, mid-body, and before reading the response.
    server.raw(b'GET /health HTTP/1.1\r\nHo', read=False)
    server.raw(b'POST /v1/models HTTP/1.1\r\nContent-Length: 10\r\n\r\n{', read=False)
    server.raw(b'GET /v1/models HTTP/1.1\r\n\r\n' * 50, read=False)
    check(server.request('GET', '/health')[0] == 200, 'alive after clients went away')


FAKE_REASONING = 'The user wants a reply.'
FAKE_CONTENT = "Hello from tt-lab's fake engine."


def chat(server, body):
    return server.request('POST', '/v1/chat/completions', body=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})


def sse_events(raw):
    """The data lines of an SSE body, in order; [DONE] must end it."""
    events = [line[6:] for line in raw.decode().split('\n') if line.startswith('data: ')]
    check(events and events[-1] == '[DONE]', 'stream ends with [DONE]')
    return [json.loads(e) for e in events[:-1]]


def test_chat(server):
    messages = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'}]
    status, body = chat(server, {'model': 'm', 'messages': messages})
    check(status == 200, f'chat status {status}: {body[:200]!r}')
    reply = json.loads(body)
    message = reply['choices'][0]['message']
    check(reply['object'] == 'chat.completion' and reply['model'] == 'm', 'chat envelope')
    check(message['role'] == 'assistant' and message['content'] == FAKE_CONTENT, 'chat content')
    check(message['reasoning_content'] == FAKE_REASONING, 'chat reasoning')
    check(reply['choices'][0]['finish_reason'] == 'stop', 'chat finish_reason')
    usage = reply['usage']
    check(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'] > 0, 'chat usage')

    # Streaming: role first, then deltas that add up to the same reply, a finish chunk, the usage chunk and [DONE].
    status, raw = chat(server, {'messages': messages, 'stream': True, 'stream_options': {'include_usage': True},
                                'temperature': 0.7, 'seed': 5})
    check(status == 200, 'stream status')
    events = sse_events(raw)
    check(events[0]['choices'][0]['delta'].get('role') == 'assistant', 'stream role first')
    content = ''.join(e['choices'][0]['delta'].get('content', '') for e in events if e['choices'])
    reasoning = ''.join(e['choices'][0]['delta'].get('reasoning_content', '') for e in events if e['choices'])
    check(content == FAKE_CONTENT and reasoning == FAKE_REASONING, 'stream text')
    check(events[-2]['choices'][0]['finish_reason'] == 'stop', 'stream finish')
    check(events[-1]['choices'] == [] and events[-1]['usage']['total_tokens'] == usage['total_tokens'], 'stream usage')

    # Continuation: a conversation extending the last one is prefilled from where they diverge (cached_tokens); the
    # same request again from its last prompt token.
    first = [{'role': 'user', 'content': 'Tell me about foxes.'}]
    a = json.loads(chat(server, {'messages': first})[1])['usage']
    b = json.loads(chat(server, {'messages': first + [{'role': 'assistant', 'content': FAKE_CONTENT},
                                                      {'role': 'user', 'content': 'More.'}]})[1])['usage']
    check(b['prompt_tokens_details']['cached_tokens'] >= a['prompt_tokens'], 'continued conversation')
    again = json.loads(chat(server, {'messages': first})[1])['usage']
    check(again['prompt_tokens_details']['cached_tokens'] == again['prompt_tokens'] - 1, 'same request again')
    other = json.loads(chat(server, {'messages': [{'role': 'user', 'content': 'Something else.'}]})[1])['usage']
    check(other['prompt_tokens_details']['cached_tokens'] < a['prompt_tokens'] - 3, 'a different conversation')

    # A prompt longer than one prefill call: keepalive comments while it prefills, then the same reply.
    long = [{'role': 'user', 'content': 'Please summarize this. ' + 'The quick brown fox jumps over the lazy dog. ' * 60}]
    status, raw = chat(server, {'messages': long, 'stream': True})
    events = sse_events(raw)
    check(status == 200 and b': prefill' in raw, 'keepalive during a long prefill')
    check(''.join(e['choices'][0]['delta'].get('content', '') for e in events) == FAKE_CONTENT, 'long prompt reply')

    # Content as text parts; a length limit.
    status, body = chat(server, {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Hi'}]}],
                                 'max_tokens': 3})
    reply = json.loads(body)
    check(status == 200 and reply['choices'][0]['finish_reason'] == 'length' and
          reply['usage']['completion_tokens'] == 3, 'max_tokens')

    # Refusals: each a 400 naming what isn't supported, and the server goes on.
    for bad in [{'messages': []}, {'messages': [{'role': 'user', 'content': 'x'}], 'n': 2},
                {'messages': [{'role': 'user', 'content': 'x'}], 'tools': [{'type': 'function'}]},
                {'messages': [{'role': 'tool', 'content': 'x'}]},
                {'messages': [{'role': 'user', 'content': 'x'}], 'tool_choice': 'required'},
                {'messages': [{'role': 'user', 'content': 'x'}, {'role': 'tool', 'tool_call_id': 'none', 'content': ''}]},
                {'messages': [{'role': 'user', 'content': 'x'}], 'temperature': -1},
                {'messages': [{'role': 'user', 'content': 'x'}], 'stop': ['\n']},
                {'messages': [{'role': 'user', 'content': 'x'}], 'max_tokens': 10 ** 8},
                {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]},
                {'messages': [{'role': 'user', 'content': 'x'}], 'surprise': 1}]:
        status, body = chat(server, bad)
        check(status == 400 and 'error' in json.loads(body), f'refused {bad}')
    check(server.request('POST', '/v1/chat/completions', body=b'{not json')[0] == 400, 'bad JSON')

    # A client that leaves mid-stream doesn't stop the server; requests queued behind a generation are answered.
    server.raw(json_request({'messages': messages, 'stream': True}), read=False)
    raw = server.raw(json_request({'messages': messages}) + json_request({'messages': messages}))
    check(statuses(raw) == [200, 200], 'pipelined generations')


WEATHER = {'name': 'get_weather', 'description': 'The weather in a city.',
           'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}
FAKE_CALL_REASONING = 'Check the weather.'
FAKE_ARGUMENTS = '{"city": "Paris \\"Rive Gauche\\""}'


def test_chat_tools(server):
    # The fake engine calls get_weather when it's offered and the conversation has no call yet.
    first = [{'role': 'user', 'content': 'Weather in Paris?'}]
    tools = [{'type': 'function', 'function': WEATHER}]
    status, body = chat(server, {'messages': first, 'tools': tools, 'tool_choice': 'auto'})
    reply = json.loads(body)
    choice = reply['choices'][0]
    check(status == 200 and choice['finish_reason'] == 'tool_calls', f'tool call finish {body[:300]!r}')
    calls = choice['message']['tool_calls']
    check(len(calls) == 1 and calls[0]['type'] == 'function' and calls[0]['id'].startswith('call_'), 'tool_calls')
    check(calls[0]['function'] == {'name': 'get_weather', 'arguments': FAKE_ARGUMENTS}, 'call name and arguments')
    check(choice['message']['content'] is None and choice['message']['reasoning_content'] == FAKE_CALL_REASONING,
          'no text with the call')

    # Streamed: the call's id and name first, then its arguments in fragments that add up.
    events = sse_events(chat(server, {'messages': first, 'tools': tools, 'stream': True})[1])
    deltas = [e['choices'][0]['delta']['tool_calls'][0] for e in events if 'tool_calls' in e['choices'][0]['delta']]
    check(deltas[0]['id'].startswith('call_') and deltas[0]['id'] != calls[0]['id'] and
          deltas[0]['function']['name'] == 'get_weather', 'stream call start')
    check(''.join(d['function'].get('arguments', '') for d in deltas) == FAKE_ARGUMENTS and
          all(d['index'] == 0 for d in deltas) and len(deltas) > 2, 'stream arguments')
    check(events[-1]['choices'][0]['finish_reason'] == 'tool_calls', 'stream finish')

    # The result back: the next reply calls again (the fake engine answers after two calls), and the round continues
    # the held context past the first prompt.
    turn = {'role': 'assistant', 'content': None, 'reasoning_content': FAKE_CALL_REASONING, 'tool_calls': calls}
    result = {'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': '18 C, "light rain"\n'}
    a = json.loads(chat(server, {'messages': first, 'tools': tools})[1])['usage']
    status, body = chat(server, {'messages': first + [turn, result], 'tools': tools})
    reply = json.loads(body)
    check(status == 200 and reply['choices'][0]['finish_reason'] == 'tool_calls', 'a second call')
    # The model's own tokens for the call replace the rendered ones, so all of the first round is held.
    cached = reply['usage']['prompt_tokens_details']['cached_tokens']
    check(cached == a['prompt_tokens'] + a['completion_tokens'] - 1, f'tool round continues the whole reply: {cached}')
    # Without its reasoning the round still continues; with other arguments it doesn't, past the first prompt.
    chat(server, {'messages': first, 'tools': tools})
    reply = json.loads(chat(server, {'messages': first + [{**turn, 'reasoning_content': None}, result],
                                     'tools': tools})[1])
    check(reply['usage']['prompt_tokens_details']['cached_tokens'] == cached, 'continues without the reasoning')
    chat(server, {'messages': first, 'tools': tools})
    other = [{**calls[0], 'function': {'name': 'get_weather', 'arguments': '{"city": "Lyon"}'}}]
    reply = json.loads(chat(server, {'messages': first + [{**turn, 'tool_calls': other}, result], 'tools': tools})[1])
    check(reply['usage']['prompt_tokens_details']['cached_tokens'] < cached, 'other arguments are rendered')

    # Three rounds, two calls and the answer: each round continues from the end of the last.
    history = first
    usage = None
    for round_index in range(3):
        reply = json.loads(chat(server, {'messages': history, 'tools': [{'type': 'function', 'function': {
            **WEATHER, 'description': 'The weather in a city; call it again for each city.'}}]})[1])
        if usage:
            check(reply['usage']['prompt_tokens_details']['cached_tokens'] ==
                  usage['prompt_tokens'] + usage['completion_tokens'] - 1, 'every round continues')
        usage = reply['usage']
        message = reply['choices'][0]['message']
        if round_index == 2:
            check(message['content'] == FAKE_CONTENT, 'answer after two calls')
            break
        call = message['tool_calls'][0]
        history = history + [{'role': 'assistant', 'content': None, 'reasoning_content': message['reasoning_content'],
                              'tool_calls': [call]}, {'role': 'tool', 'tool_call_id': call['id'], 'content': '18 C'}]

    # tool_choice none: no tools offered, so no call.
    reply = json.loads(chat(server, {'messages': first, 'tools': tools, 'tool_choice': 'none'})[1])
    check(reply['choices'][0]['finish_reason'] == 'stop', 'tool_choice none')


def test_messages_tools(server):
    first = [{'role': 'user', 'content': 'Weather in Paris?'}]
    body = {'model': 'claude-x', 'max_tokens': 200, 'messages': first,
            'tools': [{'name': 'get_weather', 'description': WEATHER['description'],
                       'input_schema': WEATHER['parameters']}]}
    status, data = messages(server, body)
    reply = json.loads(data)
    check(status == 200 and reply['stop_reason'] == 'tool_use', f'tool_use stop {data[:300]!r}')
    check([b['type'] for b in reply['content']] == ['thinking', 'tool_use'], 'tool_use blocks')
    use = reply['content'][1]
    check(use['name'] == 'get_weather' and use['input'] == json.loads(FAKE_ARGUMENTS) and
          use['id'].startswith('toolu_'), 'tool_use content')

    events = anthropic_events(messages(server, {**body, 'stream': True})[1])
    starts = [e['content_block'] for e in events if e['type'] == 'content_block_start']
    check([b['type'] for b in starts] == ['thinking', 'tool_use'] and starts[1]['name'] == 'get_weather' and
          starts[1]['input'] == {}, 'stream tool_use start')
    partial = ''.join(e['delta']['partial_json'] for e in events
                      if e['type'] == 'content_block_delta' and e['delta']['type'] == 'input_json_delta')
    check(json.loads(partial) == use['input'], 'stream input_json_delta')
    check(events[-2]['delta']['stop_reason'] == 'tool_use', 'stream stop_reason')

    turn = {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': FAKE_CALL_REASONING, 'signature': 's'},
                                             use]}
    result = {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': use['id'],
                                           'content': [{'type': 'text', 'text': '18 C'}]}]}
    reply = json.loads(messages(server, {**body, 'messages': first + [turn, result]})[1])
    check(reply['stop_reason'] == 'tool_use', 'a second call')
    first_usage = json.loads(messages(server, body)[1])['usage']
    reply = json.loads(messages(server, {**body, 'messages': first + [turn, result]})[1])
    check(reply['usage']['cache_read_input_tokens'] == first_usage['input_tokens'] +
          first_usage['cache_read_input_tokens'] + first_usage['output_tokens'] - 1, 'tool round continues')
    status, data = messages(server, {'model': 'x', 'messages': first + [turn, result], 'tools': body['tools']},
                            '/v1/messages/count_tokens')
    check(status == 200 and json.loads(data)['input_tokens'] > 0, 'count_tokens with tools')


def messages(server, body, path='/v1/messages'):
    return server.request('POST', path, body=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'})


def anthropic_events(raw):
    """(event name, data) pairs of an SSE body, each data line's event named by the line before it."""
    lines = raw.decode().split('\n')
    pairs = []
    for i, line in enumerate(lines):
        if line.startswith('data: '):
            check(i > 0 and lines[i - 1].startswith('event: '), 'each data line follows its event line')
            data = json.loads(line[6:])
            check(data['type'] == lines[i - 1][7:], 'event name matches its type')
            pairs.append(data)
    return pairs


def test_messages(server):
    body = {'model': 'claude-x', 'max_tokens': 200, 'system': [{'type': 'text', 'text': 'Be brief.'}],
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Hi'}]}]}
    status, data = messages(server, body)
    check(status == 200, f'messages status {status}: {data[:200]!r}')
    reply = json.loads(data)
    check(reply['type'] == 'message' and reply['role'] == 'assistant' and reply['model'] == 'claude-x', 'envelope')
    check([b['type'] for b in reply['content']] == ['thinking', 'text'], 'content blocks')
    check(reply['content'][0]['thinking'] == FAKE_REASONING and reply['content'][1]['text'] == FAKE_CONTENT, 'text')
    check(reply['stop_reason'] == 'end_turn' and reply['usage']['output_tokens'] > 0, 'stop and usage')

    # Streaming: message_start, a thinking block (with its signature) then a text block, message_delta, message_stop.
    status, raw = messages(server, {**body, 'stream': True, 'temperature': 0.7})
    events = anthropic_events(raw)
    types = [e['type'] for e in events]
    check(types[0] == 'message_start' and types[-2:] == ['message_delta', 'message_stop'], 'stream frame')
    starts = [e['content_block']['type'] for e in events if e['type'] == 'content_block_start']
    check(starts == ['thinking', 'text'] and types.count('content_block_stop') == 2, 'stream blocks')
    thinking = ''.join(e['delta'].get('thinking', '') for e in events if e['type'] == 'content_block_delta')
    text = ''.join(e['delta'].get('text', '') for e in events if e['type'] == 'content_block_delta')
    check(thinking == FAKE_REASONING and text == FAKE_CONTENT, 'stream text')
    check(any(e['type'] == 'content_block_delta' and e['delta']['type'] == 'signature_delta' for e in events),
          'signature')
    check(events[-2]['delta']['stop_reason'] == 'end_turn', 'stream stop_reason')

    # A long prompt pings while it prefills; max_tokens; count_tokens; an earlier turn with thinking is accepted.
    long = {**body, 'stream': True, 'messages': [{'role': 'user', 'content': 'Summarize. ' + 'The fox. ' * 200}]}
    check(b'event: ping' in messages(server, long)[1], 'ping during prefill')
    short = json.loads(messages(server, {**body, 'max_tokens': 3})[1])
    check(short['stop_reason'] == 'max_tokens' and short['usage']['output_tokens'] == 3, 'max_tokens')
    status, data = messages(server, {'model': 'x', 'messages': body['messages'], 'system': 'Be brief.'},
                            '/v1/messages/count_tokens')
    check(status == 200 and json.loads(data)['input_tokens'] == reply['usage']['input_tokens'] +
          reply['usage']['cache_read_input_tokens'], 'count_tokens')
    turns = body['messages'] + [{'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'x', 'signature': 'tt-lab'}, {'type': 'text', 'text': 'Hello.'}]},
        {'role': 'user', 'content': 'Again.'}]
    check(messages(server, {**body, 'messages': turns})[0] == 200, 'earlier thinking accepted')

    for bad in [{'messages': body['messages']}, {**body, 'tools': [{'type': 'web_search_20250305', 'name': 'w'}]},
                {**body, 'tool_choice': {'type': 'any'}},
                {**body, 'stop_sequences': ['x']}, {**body, 'messages': [{'role': 'system', 'content': 'x'}]},
                {**body, 'messages': [{'role': 'user', 'content': [{'type': 'tool_result'}]}]},
                {**body, 'surprise': True}]:
        status, data = messages(server, bad)
        check(status == 400 and json.loads(data)['type'] == 'error', f'refused {bad}')


def json_request(body, path='/v1/chat/completions'):
    data = json.dumps(body).encode()
    return (b'POST ' + path.encode() + b' HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: ' +
            str(len(data)).encode() + b'\r\n\r\n' + data)


def test_stdio(binary, model_args):
    # --stdio: the same HTTP on stdin and stdout, no socket; the session ends after the input and the last answer.
    data = (b'GET /health HTTP/1.1\r\n\r\n' + json_request({'messages': [{'role': 'user', 'content': 'Hi'}]}) +
            json_request({'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': True}))
    out = subprocess.run([binary, 'serve', *model_args, '--fake', '--stdio'], input=data, capture_output=True,
                         timeout=60)
    check(out.returncode == 0 and statuses(out.stdout) == [200, 200, 200], 'stdio session')
    check(out.stdout.count(FAKE_CONTENT.encode()) == 1 and out.stdout.endswith(b'data: [DONE]\n\n'), 'stdio replies')


def test_api_key(binary, model_args):
    with tempfile.NamedTemporaryFile('w', suffix='.key', delete=False) as f:
        f.write('sekrit\n')
    try:
        server = Server(binary, model_args, ['--api-key-file', f.name])
        check(server.request('GET', '/health')[0] == 200, 'health needs no key')
        check(server.request('GET', '/v1/models')[0] == 401, 'no key')
        check(server.request('GET', '/v1/models', headers={'Authorization': 'Bearer wrong'})[0] == 401, 'wrong key')
        check(server.request('GET', '/v1/models', headers={'Authorization': 'Bearer sekrit'})[0] == 200, 'bearer')
        check(server.request('GET', '/v1/models', headers={'x-api-key': 'sekrit'})[0] == 200, 'x-api-key')
        server.stop()
    finally:
        os.unlink(f.name)


def fuzz(server, count):
    seeds = [b'GET /health HTTP/1.1\r\nHost: x\r\n\r\n',
             b'POST /v1/models HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}',
             b'GET /v1/models HTTP/1.0\r\nConnection: close\r\n\r\n',
             json_request({'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': True, 'max_tokens': 4}),
             json_request({'messages': [{'role': 'system', 'content': 'x'}, {'role': 'user', 'content': 'y'}],
                           'temperature': 0.5, 'top_p': 0.9, 'seed': 1, 'max_tokens': 4}),
             json_request({'messages': [{'role': 'user', 'content': 'y'}, {'role': 'assistant', 'tool_calls': [
                 {'id': 'c', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{}'}}]},
                 {'role': 'tool', 'tool_call_id': 'c', 'content': 'z'}], 'max_tokens': 30, 'stream': True,
                 'tools': [{'type': 'function', 'function': WEATHER}]}),
             json_request({'model': 'x', 'max_tokens': 4, 'stream': True, 'system': 'x',
                           'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'y'}]}]},
                          '/v1/messages')]
    rng = random.Random(1)
    for _ in range(count):
        data = bytearray(rng.choice(seeds))
        for _ in range(rng.randint(1, 6)):
            op = rng.randrange(4)
            at = rng.randrange(len(data) + 1)
            if op == 0 and data:
                del data[at % len(data)]
            elif op == 1:
                data[at:at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
            elif op == 2 and data:
                data[at % len(data)] = rng.randrange(256)
            else:
                data[at:at] = rng.choice([b'\r\n', b'\r\n\r\n', b':', b' ', b'Content-Length: 5\r\n'])
        try:
            with socket.create_connection(('127.0.0.1', server.port), timeout=5) as s:
                s.sendall(bytes(data))
                s.shutdown(socket.SHUT_WR)
                while s.recv(65536):
                    pass
        except OSError:
            pass
    check(server.request('GET', '/health')[0] == 200, 'alive after fuzzing')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary')
    parser.add_argument('--hf', required=True)
    parser.add_argument('--fuzz', type=int, default=2000)
    args = parser.parse_args()
    model_args = ['--hf', args.hf]
    server = Server(args.binary, model_args)
    try:
        test_routes(server)
        test_connections(server)
        test_chat(server)
        test_chat_tools(server)
        test_messages(server)
        test_messages_tools(server)
        fuzz(server, args.fuzz)
    finally:
        server.stop()
    test_api_key(args.binary, model_args)
    test_stdio(args.binary, model_args)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        for log in Server.logs:
            log.seek(0)
            sys.stderr.write(log.read())
        raise
