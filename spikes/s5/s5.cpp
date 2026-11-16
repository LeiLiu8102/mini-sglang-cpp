#include <zmq.hpp>
#include <msgpack.hpp>
#include <nlohmann/json.hpp>
#include <minja/chat-template.hpp>
#include <drogon/drogon.h>
#include <tokenizers_cpp.h>
#include <cstdio>

int main() {
  // zmq: ipc push/pull roundtrip
  zmq::context_t ctx; zmq::socket_t pull(ctx, zmq::socket_type::pull), push(ctx, zmq::socket_type::push);
  pull.bind("ipc:///tmp/s5.ipc"); push.connect("ipc:///tmp/s5.ipc");
  push.send(zmq::buffer(std::string("hello")), zmq::send_flags::none);
  zmq::message_t m; (void)pull.recv(m);
  std::printf("zmq: %s\n", m.to_string().c_str());
  // msgpack: map with __type__
  msgpack::sbuffer sb; msgpack::packer<msgpack::sbuffer> pk(sb);
  pk.pack_map(2); pk.pack("__type__"); pk.pack("UserMsg"); pk.pack("uid"); pk.pack(7);
  auto oh = msgpack::unpack(sb.data(), sb.size());
  std::printf("msgpack: %s\n", [&]{ std::stringstream s; s << oh.get(); return s.str(); }().c_str());
  // minja
  minja::chat_template tmpl("{% for m in messages %}<{{m.role}}>{{m.content}}{% endfor %}", "", "");
  minja::chat_template_inputs in; in.messages = nlohmann::json::parse(R"([{"role":"user","content":"hi"}])");
  std::printf("minja: %s\n", tmpl.apply(in).c_str());
  // drogon: just touch an API
  auto resp = drogon::HttpResponse::newAsyncStreamResponse([](drogon::ResponseStreamPtr) {});
  std::printf("drogon: stream resp %s\n", resp ? "ok" : "null");
  // tokenizers-cpp: symbol link check only (needs a tokenizer.json)
  std::printf("tokenizers_cpp: Tokenizer::FromBlobJSON at %p\n", (void*)&tokenizers::Tokenizer::FromBlobJSON);
  return 0;
}
