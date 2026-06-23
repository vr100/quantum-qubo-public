import json

# assuming all elements in names list is present in old_conf
def override_config(old_conf, new_conf, names=[]):
  all_keys = names if len(names) > 0 else \
    old_conf.keys() | new_conf.keys()
  results = {key: (new_conf[key] if key in new_conf else old_conf[key])
    for key in all_keys}
  return results

def read_config(file_path):
  config = {}
  with open(file_path, 'r') as file:
    config = json.load(file)
  return config

def load_config(file_path, names):
  config = read_config(file_path)
  results = {key: config[key] for key in names if key in config }
  return results

def verify_config(config_map, names):
  for key in names:
    if key not in config_map:
      print(f"missing key : {key} in config")
      return False
  return True

def load_config_with_index_override(file_path, device, count):
  config = read_config(file_path)
  if device not in config:
    print(f"{device} not found in config")
    return {}
  config = config[device]
  default = config["default"]
  overrides = config["overrides"]
  index_config = {}
  for item in overrides:
    override_indices, item_config = item["_indices"], item["config"]
    for index in override_indices:
      old_config = index_config[index] if index in index_config else {}
      index_config[index] = override_config(old_config, item_config)
  for index in range(count):
    item_config = index_config[index] if index in index_config else {}
    index_config[index] = override_config(default, item_config)
  return index_config

def load_config_with_sections(file_path):
  config = read_config(file_path)
  sections_with_parent = []
  for key,item in config.items():
    if "_parent" in item:
      sections_with_parent.append(key)
  for section in sections_with_parent:
    parent_sections = config[section]["_parent"]
    for parent_section in parent_sections:
      config[section] = override_config(config[parent_section], config[section])
  return config
