use std::collections::{HashMap, HashSet};

use agent_core::strng;
use serde_json::{Map, Value};

use crate::AIError;
use crate::types::responses::{self as wire, typed as responses};

pub(crate) const NAMESPACE_SEPARATOR: &str = "__";
/// Namespace descriptions are copied onto every member; bound the total copied so a small
/// request cannot expand into a huge upstream one.
const MAX_COPIED_DESCRIPTION_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
struct OriginalTool {
	namespace: String,
	name: String,
}

#[derive(Debug, Clone, Default)]
struct WireTools {
	namespaces: Vec<Map<String, Value>>,
	members: HashMap<String, (usize, Value)>,
	rewritten_choice: Option<(String, String)>,
}

impl WireTools {
	fn restore(&self, response: &mut Value) -> bool {
		let mut changed = false;
		if let Some(tools) = response.get_mut("tools").and_then(Value::as_array_mut) {
			let (mut out, mut pos) = (Vec::with_capacity(tools.len()), HashMap::new());
			for tool in tools.drain(..) {
				let Some((ns_idx, member)) = flat_fn(&tool).and_then(|n| self.members.get(n)) else {
					out.push(tool);
					continue;
				};
				changed = true;
				let idx = *pos.entry(*ns_idx).or_insert_with(|| {
					let mut orig = self.namespaces[*ns_idx].clone();
					orig.insert("tools".into(), Value::Array(Vec::new()));
					out.push(Value::Object(orig));
					out.len() - 1
				});
				out[idx]["tools"]
					.as_array_mut()
					.unwrap()
					.push(member.clone());
			}
			*tools = out;
		}
		if let Some((alias, orig)) = &self.rewritten_choice
			&& let Some(c) = response.get_mut("tool_choice")
			&& c["type"] == "function"
			&& c["name"] == alias.as_str()
		{
			c["name"] = orig.as_str().into();
			changed = true;
		}
		changed
	}
}

/// Request-local aliases
#[derive(Debug, Clone, Default)]
pub struct NamespaceToolMap {
	aliases: HashMap<String, OriginalTool>,
	wire_tools: Option<Box<WireTools>>,
}

impl NamespaceToolMap {
	/// Convert a parsed Responses request, rewriting namespace definitions, forced function choices,
	/// and function-call history for Chat Completions and Bedrock Converse.
	pub fn convert_and_rewrite(
		req: &wire::Request,
	) -> Result<(responses::CreateResponse, Self), AIError> {
		let mut value = serde_json::to_value(req)
			.map_err(|err| AIError::RequestParsing(crate::InputFormat::Responses, err))?;
		let map = Self::rewrite_value(&mut value, None)?.unwrap_or_default();
		let typed = serde_json::from_value(value)
			.map_err(|err| AIError::RequestParsing(crate::InputFormat::Responses, err))?;
		Ok((typed, map))
	}

	pub fn rewrite_native_responses_body(
		body: &mut Vec<u8>,
		limit: usize,
	) -> Result<Option<Self>, AIError> {
		if memchr::memmem::find(body, b"namespace").is_none() {
			return Ok(None);
		}
		let mut req = serde_json::from_slice(body).map_err(AIError::RequestMarshal)?;
		let Some(map) = Self::rewrite_value(&mut req, Some(limit))? else {
			return Ok(None);
		};
		*body = serde_json::to_vec(&req).map_err(AIError::RequestMarshal)?;
		Ok(Some(map))
	}

	fn rewrite_value(req: &mut Value, limit: Option<usize>) -> Result<Option<Self>, AIError> {
		let native = limit.is_some();
		let mut map = Self::default();
		let mut rem = limit.map_or(MAX_COPIED_DESCRIPTION_BYTES, |l| {
			MAX_COPIED_DESCRIPTION_BYTES.min(l)
		});
		let mut names = HashSet::new();
		let mut has_ns = false;

		if let Some(tools) = req.get_mut("tools").and_then(Value::as_array_mut) {
			has_ns = tools.iter().any(|t| t["type"] == "namespace");
			if has_ns || !native {
				let mut wire = (native && has_ns).then(Box::<WireTools>::default);
				for tool in std::mem::take(tools) {
					if tool["type"] != "namespace" {
						if let Some(n) = flat_fn(&tool)
							&& !names.insert(n.to_owned())
						{
							return Err(dup_err(n));
						}
						tools.push(tool);
						continue;
					}
					let Value::Object(mut orig) = tool else {
						continue;
					};
					let ns = orig
						.get("name")
						.and_then(Value::as_str)
						.map(str::to_owned)
						.ok_or_else(|| missing("namespace missing name"))?;
					let ns_desc = orig
						.get("description")
						.and_then(Value::as_str)
						.unwrap_or("")
						.to_owned();
					let Some(Value::Array(members)) = orig.remove("tools") else {
						return Err(missing("namespace missing tools"));
					};
					let ns_idx = if let Some(w) = wire.as_deref_mut() {
						let idx = w.namespaces.len();
						w.namespaces.push(orig);
						idx
					} else {
						0
					};
					for mut f in members {
						match f["type"].as_str() {
							Some("function") if native && f["defer_loading"] == true => {
								return Err(unsupported(
									"deferred namespace tools cannot be flattened for native Responses",
								));
							},
							Some("function") => {},
							Some("custom") => {
								return Err(unsupported(
									"namespaced custom tools cannot be converted to function tools",
								));
							},
							_ => return Err(unsupported("unsupported namespace tool member type")),
						}
						let fn_name = f["name"]
							.as_str()
							.map(str::to_owned)
							.ok_or_else(|| missing("namespace member missing name"))?;
						let alias = format!("{ns}{NAMESPACE_SEPARATOR}{fn_name}");
						if !names.insert(alias.clone()) {
							return Err(dup_err(&alias));
						}
						charge_expansion(&mut rem, 2 * alias.len() + ns.len() + ns_desc.len() + 2)?;
						if let Some(w) = wire.as_deref_mut() {
							w.members.insert(alias.clone(), (ns_idx, f.clone()));
						}
						map.aliases.insert(
							alias.clone(),
							OriginalTool {
								namespace: ns.clone(),
								name: fn_name,
							},
						);
						f["name"] = alias.into();
						if let Some(desc) =
							flatten_description(&ns_desc, f["description"].as_str().map(str::to_owned))
						{
							f["description"] = desc.into();
						}
						tools.push(f);
					}
				}
				map.wire_tools = wire;
			} else {
				names.extend(tools.iter().filter_map(flat_fn).map(str::to_owned));
			}
		}

		if !native || (has_ns && !map.is_empty()) {
			let choice = &req["tool_choice"];
			if choice["type"] == "allowed_tools" {
				return Err(unsupported(if native {
					"allowed_tools tool choice is unsupported when flattening namespace tools"
				} else {
					"allowed_tools tool choice is unsupported for Chat Completions and Bedrock Converse"
				}));
			}
			if let Some(name) = (choice["type"] == "function")
				.then(|| choice["name"].as_str())
				.flatten()
				&& !names.contains(name)
				&& let Some(alias) = map.member_choice_alias(name)?
			{
				if let Some(w) = map.wire_tools.as_deref_mut() {
					w.rewritten_choice = Some((alias.clone(), name.to_owned()));
				}
				req["tool_choice"]["name"] = alias.into();
			}
		}

		if let Some(lim) = limit
			&& has_ns
			&& !map.is_empty()
		{
			const ENV: usize =
				br#"data: {"type":"response.created","response":{"tools":,"tool_choice":}}"#.len();
			let json_len = |v: &Value| {
				serde_json::to_vec(v)
					.map(|b| b.len())
					.map_err(AIError::RequestMarshal)
			};
			if json_len(&req["tools"])? + json_len(&req["tool_choice"])? + ENV > lim {
				return Err(AIError::RequestTooLarge);
			}
		}

		for item in req
			.get_mut("input")
			.and_then(Value::as_array_mut)
			.into_iter()
			.flatten()
		{
			let Some((ns, name)) = wire_call(item) else {
				continue;
			};
			let alias = format!("{ns}{NAMESPACE_SEPARATOR}{name}");
			let original = OriginalTool {
				namespace: ns.to_owned(),
				name: name.to_owned(),
			};
			let collides = match map.aliases.get(&alias) {
				Some(existing) => existing != &original,
				None => names.contains(&alias),
			};
			if collides {
				return Err(AIError::UnsupportedConversion(strng::format!(
					"history function call collides with another tool: {alias}"
				)));
			}
			map.aliases.insert(alias.clone(), original);
			if let Some(obj) = item.as_object_mut() {
				obj.insert("name".into(), alias.into());
				obj.remove("namespace");
			}
		}

		Ok((!map.is_empty() || map.wire_tools.is_some()).then_some(map))
	}

	fn restore_wire_call(&self, item: &mut Value) -> bool {
		let Some(orig) = (item["type"] == "function_call")
			.then(|| item["name"].as_str())
			.flatten()
			.and_then(|n| self.aliases.get(n))
		else {
			return false;
		};
		item["namespace"] = orig.namespace.as_str().into();
		item["name"] = orig.name.as_str().into();
		true
	}

	pub fn restore_native_response(&self, response: &mut wire::Response) {
		if let Some(w) = &self.wire_tools {
			w.restore(&mut response.rest);
		}
		for item in &mut response.output {
			self.restore_item(item);
		}
	}

	pub(crate) fn restore_wire_event(&self, event: &mut Value) -> bool {
		match event["type"].as_str() {
			Some("response.output_item.added" | "response.output_item.done") => event
				.get_mut("item")
				.is_some_and(|i| self.restore_wire_call(i)),
			Some("response.function_call_arguments.done") => {
				let Some(orig) = event["name"].as_str().and_then(|n| self.aliases.get(n)) else {
					return false;
				};
				event["name"] = orig.name.as_str().into();
				true
			},
			Some(kind) if kind.starts_with("response.") => {
				let Some(r) = event.get_mut("response") else {
					return false;
				};
				let mut changed = self.wire_tools.as_deref().is_some_and(|w| w.restore(r));
				for item in r["output"].as_array_mut().into_iter().flatten() {
					changed |= self.restore_wire_call(item);
				}
				changed
			},
			_ => false,
		}
	}

	fn member_choice_alias(&self, name: &str) -> Result<Option<String>, AIError> {
		let mut matches = self
			.aliases
			.iter()
			.filter(|(_, original)| original.name == name);
		match (matches.next(), matches.next()) {
			(Some((alias, _)), None) => Ok(Some(alias.clone())),
			(Some(_), Some(_)) => Err(AIError::UnsupportedConversion(strng::format!(
				"ambiguous namespaced tool choice: {name}; use namespace__function to select a member"
			))),
			_ => Ok(None),
		}
	}

	pub fn is_empty(&self) -> bool {
		self.aliases.is_empty()
	}

	pub fn restore_item(&self, item: &mut responses::OutputItem) {
		if let responses::OutputItem::FunctionCall(call) = item
			&& let Some(original) = self.aliases.get(&call.name)
		{
			call.namespace = Some(original.namespace.clone());
			call.name = original.name.clone();
		}
	}

	pub fn restore_response(&self, response: &mut responses::Response) {
		for item in &mut response.output {
			self.restore_item(item);
		}
	}

	pub fn restore_event(&self, event: &mut responses::ResponseStreamEvent) {
		use responses::ResponseStreamEvent as Event;
		match event {
			Event::ResponseOutputItemAdded(event) => self.restore_item(&mut event.item),
			Event::ResponseOutputItemDone(event) => self.restore_item(&mut event.item),
			Event::ResponseCompleted(event) => self.restore_response(&mut event.response),
			Event::ResponseIncomplete(event) => self.restore_response(&mut event.response),
			Event::ResponseFailed(event) => self.restore_response(&mut event.response),
			Event::ResponseFunctionCallArgumentsDone(event) => {
				if let Some(original) = event.name.as_ref().and_then(|name| self.aliases.get(name)) {
					event.name = Some(original.name.clone());
				}
			},
			_ => {},
		}
	}
}

fn dup_err(name: &str) -> AIError {
	AIError::UnsupportedConversion(strng::format!("duplicate upstream tool name: {name}"))
}
fn unsupported(msg: &'static str) -> AIError {
	AIError::UnsupportedConversion(strng::new(msg))
}
fn missing(msg: &'static str) -> AIError {
	AIError::MissingField(strng::new(msg))
}
fn charge_expansion(remaining: &mut usize, bytes: usize) -> Result<(), AIError> {
	*remaining = remaining
		.checked_sub(bytes)
		.ok_or(AIError::RequestTooLarge)?;
	Ok(())
}
fn flatten_description(namespace: &str, description: Option<String>) -> Option<String> {
	if namespace.is_empty() {
		return description;
	}
	let mut combined = namespace.to_owned();
	if let Some(d) = description.filter(|t| !t.is_empty()) {
		combined.push_str("\n\n");
		combined.push_str(&d);
	}
	Some(combined)
}
fn flat_fn(tool: &Value) -> Option<&str> {
	if tool["type"] == "function" {
		tool["name"].as_str()
	} else {
		None
	}
}
fn wire_call(item: &Value) -> Option<(&str, &str)> {
	if item["type"] != "function_call" {
		return None;
	}
	Some((
		item["namespace"].as_str().filter(|s| !s.is_empty())?,
		item["name"].as_str()?,
	))
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;

	#[test]
	fn rewrite_errors_and_native_edges() {
		let rw = |v: &mut Value, lim| NamespaceToolMap::rewrite_value(v, lim);

		let mut big = json!({
			"input": "hi",
			"tools": [{"type": "namespace", "name": "n".repeat(1024 * 1024), "description": "", "tools": (0..4).map(|i| json!({"type": "function", "name": format!("tool_{i}")})).collect::<Vec<_>>()}]
		});
		assert!(matches!(rw(&mut big, None), Err(AIError::RequestTooLarge)));

		let mut echo = json!({"input": "hi", "tools": [{"type": "namespace", "name": "docs", "description": "\n".repeat(150), "tools": [{"type": "function", "name": "read"}, {"type": "function", "name": "search"}]}]});
		assert!(serde_json::to_vec(&echo).unwrap().len() < 600);
		assert!(matches!(
			rw(&mut echo, Some(600)),
			Err(AIError::RequestTooLarge)
		));

		// Cases rejected identically in both upstream and native modes.
		for (s, msg) in [
			(
				r#"{"tools":[{"type":"function","name":"a__b"},{"type":"namespace","name":"a","description":"","tools":[{"type":"function","name":"b"}]}]}"#,
				"duplicate upstream tool name: a__b",
			),
			(
				r#"{"tools":[{"type":"namespace","name":"a__b","description":"","tools":[{"type":"function","name":"c"}]},{"type":"namespace","name":"a","description":"","tools":[{"type":"function","name":"b__c"}]}]}"#,
				"duplicate upstream tool name: a__b__c",
			),
			(
				r#"{"tools":[{"type":"namespace","name":"a","description":"","tools":[{"type":"function","name":"b"},{"type":"function","name":"b"}]}]}"#,
				"duplicate upstream tool name: a__b",
			),
			(
				r#"{"tools":[{"type":"namespace","name":"one","description":"","tools":[{"type":"function","name":"js"}]},{"type":"namespace","name":"two","description":"","tools":[{"type":"function","name":"js"}]}],"tool_choice":{"type":"function","name":"js"}}"#,
				"ambiguous namespaced tool choice: js; use namespace__function to select a member",
			),
			(
				r#"{"tools":[{"type":"function","name":"kernel__js"}],"input":[{"type":"function_call","call_id":"call_1","namespace":"kernel","name":"js","arguments":"{}"}]}"#,
				"history function call collides with another tool: kernel__js",
			),
		] {
			for lim in [None, Some(4096)] {
				let mut v: Value = serde_json::from_str(s).unwrap();
				assert!(
					matches!(rw(&mut v, lim), Err(AIError::UnsupportedConversion(m)) if m.as_str() == msg),
					"{msg} ({lim:?})"
				);
			}
		}

		// Mode-specific error cases.
		for (s, lim, msg) in [
			(
				r#"{"tools":[{"type":"function","name":"js"},{"type":"function","name":"js"}]}"#,
				None,
				"duplicate upstream tool name: js",
			),
			(
				r#"{"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"js"}]}}"#,
				None,
				"allowed_tools tool choice is unsupported for Chat Completions and Bedrock Converse",
			),
			(
				r#"{"input":"hi","tools":[{"type":"namespace","name":"docs","tools":[{"type":"function","name":"search","defer_loading":true}]}]}"#,
				Some(4096),
				"deferred namespace tools cannot be flattened for native Responses",
			),
		] {
			let mut v: Value = serde_json::from_str(s).unwrap();
			assert!(
				matches!(rw(&mut v, lim), Err(AIError::UnsupportedConversion(m)) if m.as_str() == msg),
				"{msg}"
			);
		}

		// Same function name across namespaces flattens distinctly and accepts qualified choice.
		let mut multi: Value = serde_json::from_str(r#"{"tools":[{"type":"namespace","name":"docs","tools":[{"type":"function","name":"search"}]},{"type":"namespace","name":"code","tools":[{"type":"function","name":"search"}]}],"tool_choice":{"type":"function","name":"docs__search"}}"#).unwrap();
		assert!(rw(&mut multi, Some(4096)).unwrap().is_some());
		assert_eq!(
			(
				&multi["tools"][0]["name"],
				&multi["tools"][1]["name"],
				&multi["tool_choice"]["name"]
			),
			(
				&json!("docs__search"),
				&json!("code__search"),
				&json!("docs__search")
			)
		);

		let mut empty: Value = serde_json::from_str(
			r#"{"input":"hi","tools":[{"type":"namespace","name":"docs","tools":[]}]}"#,
		)
		.unwrap();
		assert!(rw(&mut empty, Some(4096)).unwrap().unwrap().is_empty());
		assert_eq!(empty["tools"], json!([]));
		assert!(rw(&mut empty, Some(4096)).unwrap().is_none());
		assert!(
			NamespaceToolMap::rewrite_native_responses_body(&mut br#"{"input":"hi"}"#.to_vec(), 4096)
				.unwrap()
				.is_none()
		);
	}

	#[test]
	fn choices_accept_unique_members_and_explicit_aliases() {
		for name in ["js", "kernel__js"] {
			let request: wire::Request = serde_json::from_value(json!({
				"input": [{"type": "function_call", "call_id": "call_1", "namespace": "", "name": "plain", "arguments": "{}"}],
				"tools": [{"type": "namespace", "name": "kernel", "description": "", "tools": [{"type": "function", "name": "js"}]}],
				"tool_choice": {"type": "function", "name": name}
			}))
			.unwrap();
			let (typed, _) = NamespaceToolMap::convert_and_rewrite(&request).unwrap();
			let request = serde_json::to_value(typed).unwrap();
			assert_eq!(request["tool_choice"]["name"], "kernel__js");
			assert_eq!(request["input"][0]["namespace"], "");
		}
	}
}
