window.CVDL_DATA = {
  "exp1": {
    "models": [
      {
        "name": "HOG-MLP",
        "params": 991958,
        "best_epoch": 50,
        "train_sec": 58.5,
        "infer_ms": 1.16,
        "pub_val": 77.06,
        "hw_val": 47.06,
        "pub_test": 73.93,
        "pub_test_correct": 173168,
        "pub_test_total": 234228,
        "hw_test": 49.34,
        "hw_test_correct": 149,
        "hw_test_total": 302,
        "old_pub_test": 73.95,
        "old_hw_test": 48.68,
        "old_epoch": 49
      },
      {
        "name": "BasicCNN",
        "best_epoch": 47,
        "params": 793334,
        "train_sec": 2973.9,
        "pub_val": 95.2,
        "hw_val": 78.01,
        "pub_test": 93.49,
        "pub_test_correct": 218975,
        "pub_test_total": 234228,
        "hw_test": 86.09,
        "hw_test_correct": 260,
        "hw_test_total": 302,
        "infer_ms": 0.719,
        "old_pub_test": 91.47,
        "old_hw_test": 87.09,
        "old_epoch": 15
      },
      {
        "name": "SmallResNet",
        "best_epoch": 50,
        "params": 1202294,
        "train_sec": 3956.1,
        "pub_val": 96.62,
        "hw_val": 50.38,
        "pub_test": 95.38,
        "pub_test_correct": 223418,
        "pub_test_total": 234228,
        "hw_test": 58.61,
        "hw_test_correct": 177,
        "hw_test_total": 302,
        "infer_ms": 1.799,
        "old_pub_test": 94.62,
        "old_hw_test": 88.41,
        "old_epoch": 21
      },
      {
        "name": "DS-CNN",
        "best_epoch": 47,
        "params": 623766,
        "train_sec": 4041.1,
        "pub_val": 94.31,
        "hw_val": 68.03,
        "pub_test": 92.67,
        "pub_test_correct": 217062,
        "pub_test_total": 234228,
        "hw_test": 80.79,
        "hw_test_correct": 244,
        "hw_test_total": 302,
        "infer_ms": 0.878,
        "old_pub_test": 92.44,
        "old_hw_test": 89.74,
        "old_epoch": 38
      }
    ],
    "dataset": {
      "public": {
        "name": "CASIA-HWDB1.1",
        "classes": 3926,
        "writers": 300,
        "total": 1172907,
        "train": 797893,
        "val": 140786,
        "test": 234228
      },
      "handwritten": {
        "val_chars": 391,
        "val_classes": 208,
        "test_total": 303,
        "test_eval": 302,
        "test_classes": 171
      }
    },
    "finetune": [
      {
        "model": "BasicCNN",
        "strategy": "Zero-shot",
        "hw_test": 87.09,
        "delta": "—",
        "casia10k": 91.14,
        "forget": "—"
      },
      {
        "model": "BasicCNN",
        "strategy": "仅微调分类头",
        "hw_test": 89.74,
        "delta": "+2.65%",
        "casia10k": 90.01,
        "forget": "−1.13%"
      },
      {
        "model": "BasicCNN",
        "strategy": "全参数微调",
        "hw_test": 96.69,
        "delta": "+9.60%",
        "casia10k": 86.86,
        "forget": "−4.28%"
      },
      {
        "model": "SmallResNet",
        "strategy": "Zero-shot",
        "hw_test": 88.41,
        "delta": "—",
        "casia10k": 94.51,
        "forget": "—"
      },
      {
        "model": "SmallResNet",
        "strategy": "仅微调分类头",
        "hw_test": 90.07,
        "delta": "+1.66%",
        "casia10k": 94.31,
        "forget": "−0.20%"
      },
      {
        "model": "SmallResNet",
        "strategy": "全参数微调",
        "hw_test": 97.68,
        "delta": "+9.27%",
        "casia10k": 92.32,
        "forget": "−2.19%"
      },
      {
        "model": "DS-CNN",
        "strategy": "Zero-shot",
        "hw_test": 89.74,
        "delta": "—",
        "casia10k": 92.2,
        "forget": "—"
      },
      {
        "model": "DS-CNN",
        "strategy": "仅微调分类头",
        "hw_test": 90.07,
        "delta": "+0.33%",
        "casia10k": 91.67,
        "forget": "−0.53%"
      },
      {
        "model": "DS-CNN",
        "strategy": "全参数微调",
        "hw_test": 95.03,
        "delta": "+5.29%",
        "casia10k": 86.03,
        "forget": "−6.17%"
      }
    ],
    "norm_ablation": [
      {
        "id": "A1",
        "norm": "BN",
        "bs": 8,
        "val": "97.81 ± 0.21",
        "test": "96.54 ± 0.34",
        "best_ep": 46.0,
        "sec": 4.948,
        "mem": 69.61,
        "lat": 0.7458
      },
      {
        "id": "A2",
        "norm": "BN",
        "bs": 16,
        "val": "97.49 ± 0.28",
        "test": "95.78 ± 0.21",
        "best_ep": 29.7,
        "sec": 2.663,
        "mem": 81.15,
        "lat": 0.7458
      },
      {
        "id": "A3",
        "norm": "BN",
        "bs": 32,
        "val": "97.58 ± 0.21",
        "test": "95.56 ± 0.55",
        "best_ep": 31.0,
        "sec": 1.886,
        "mem": 146.91,
        "lat": 0.7458
      },
      {
        "id": "A4",
        "norm": "BN",
        "bs": 64,
        "val": "97.58 ± 0.21",
        "test": "95.78 ± 0.51",
        "best_ep": 38.0,
        "sec": 1.811,
        "mem": 288.23,
        "lat": 0.7458
      },
      {
        "id": "B1",
        "norm": "LN",
        "bs": 8,
        "val": "96.75 ± 0.29",
        "test": "95.05 ± 0.15",
        "best_ep": 44.0,
        "sec": 4.412,
        "mem": 133.5,
        "lat": 1.3673
      },
      {
        "id": "B2",
        "norm": "LN",
        "bs": 16,
        "val": "94.75 ± 0.45",
        "test": "92.74 ± 0.73",
        "best_ep": 45.0,
        "sec": 3.336,
        "mem": 133.73,
        "lat": 1.3673
      },
      {
        "id": "B3",
        "norm": "LN",
        "bs": 32,
        "val": "94.05 ± 0.89",
        "test": "92.76 ± 0.27",
        "best_ep": 46.7,
        "sec": 2.572,
        "mem": 257.84,
        "lat": 1.3673
      },
      {
        "id": "B4",
        "norm": "LN",
        "bs": 64,
        "val": "91.82 ± 1.62",
        "test": "91.51 ± 0.86",
        "best_ep": 47.7,
        "sec": 2.795,
        "mem": 512.34,
        "lat": 1.3673
      }
    ],
    "ocr": [
      {
        "page": "验证页 (391)",
        "p": "94.88%",
        "r": "99.49%",
        "f1": "97.13%",
        "rec": "SmallResNet (ZS)",
        "top1": "84.58%",
        "cer": "20.46%",
        "sec": "3.08"
      },
      {
        "page": "测试页 (303)",
        "p": "97.69%",
        "r": "97.69%",
        "f1": "97.69%",
        "rec": "SmallResNet (ZS)",
        "top1": "87.16%",
        "cer": "12.87%",
        "sec": "11.73"
      },
      {
        "page": "测试页 (303)",
        "p": "97.69%",
        "r": "97.69%",
        "f1": "97.69%",
        "rec": "SmallResNet (FT)",
        "top1": "94.93%",
        "cer": "5.61%",
        "sec": "11.59"
      }
    ],
    "manual_grad": [
      {
        "obj": "ManualConv2d",
        "qty": "前向输出",
        "pytorch": "0.0",
        "num": "—"
      },
      {
        "obj": "ManualConv2d",
        "qty": "输入梯度 dX / 权重梯度 dW",
        "pytorch": "4.44e-16 / 7.11e-15",
        "num": "3.54e-09 / 4.53e-09"
      },
      {
        "obj": "ManualConv2d",
        "qty": "偏置梯度 db",
        "pytorch": "5.33e-15",
        "num": "—"
      },
      {
        "obj": "ManualMaxPool2d",
        "qty": "前向输出 / 输入梯度 dX",
        "pytorch": "0.0 / 0.0",
        "num": "— / 5.82e-10"
      },
      {
        "obj": "端到端 ManualCNN",
        "qty": "Loss / Logits / dX",
        "pytorch": "4.00e-14 / 8.88e-16 / 2.43e-17",
        "num": "—"
      },
      {
        "obj": "BasicCNN 首层",
        "qty": "前向 / dX / dW",
        "pytorch": "0.0 / 1.78e-15 / 3.41e-13",
        "num": "—"
      }
    ]
  },
  "exp2": {
    "rnn": {
      "model_type": "rnn",
      "param_count": 13707340,
      "best_epoch": 3,
      "best_val_loss": 2.5759,
      "best_val_acc": 47.21,
      "avg_epoch_time_sec": 132.96,
      "total_train_time_sec": 2659.2,
      "inference_ms_per_image": 11.241,
      "overall_bleu": {
        "BLEU-1": 67.42,
        "BLEU-2": 49.53,
        "BLEU-3": 35.05,
        "BLEU-4": 24.6,
        "count": 5000
      },
      "length_buckets": {
        "short_1_10": {
          "BLEU-1": 63.61,
          "BLEU-2": 47.08,
          "BLEU-3": 33.83,
          "BLEU-4": 24.22,
          "count": 534
        },
        "medium_11_20": {
          "BLEU-1": 67.79,
          "BLEU-2": 49.79,
          "BLEU-3": 35.2,
          "BLEU-4": 24.65,
          "count": 4300
        },
        "long_21_30": {
          "BLEU-1": 69.97,
          "BLEU-2": 50.54,
          "BLEU-3": 35.04,
          "BLEU-4": 24.29,
          "count": 166
        }
      }
    },
    "lstm": {
      "model_type": "lstm",
      "param_count": 15939148,
      "best_epoch": 3,
      "best_val_loss": 2.3485,
      "best_val_acc": 50.2,
      "avg_epoch_time_sec": 144.46,
      "total_train_time_sec": 2889.195,
      "inference_ms_per_image": 11.77,
      "overall_bleu": {
        "BLEU-1": 69.95,
        "BLEU-2": 52.26,
        "BLEU-3": 37.61,
        "BLEU-4": 26.89,
        "count": 5000
      },
      "length_buckets": {
        "short_1_10": {
          "BLEU-1": 67.0,
          "BLEU-2": 49.96,
          "BLEU-3": 36.16,
          "BLEU-4": 26.12,
          "count": 534
        },
        "medium_11_20": {
          "BLEU-1": 70.26,
          "BLEU-2": 52.57,
          "BLEU-3": 37.88,
          "BLEU-4": 27.11,
          "count": 4300
        },
        "long_21_30": {
          "BLEU-1": 71.06,
          "BLEU-2": 51.35,
          "BLEU-3": 34.83,
          "BLEU-4": 23.55,
          "count": 166
        }
      }
    },
    "own_test_bleu": {
      "rnn_greedy": {
        "BLEU-1": 34.35,
        "BLEU-2": 23.69,
        "BLEU-3": 15.02,
        "BLEU-4": 8.63,
        "count": 21
      },
      "lstm_greedy": {
        "BLEU-1": 35.98,
        "BLEU-2": 23.32,
        "BLEU-3": 13.31,
        "BLEU-4": 6.63,
        "count": 21
      },
      "lstm_beam3": {
        "BLEU-1": 34.63,
        "BLEU-2": 21.45,
        "BLEU-3": 11.8,
        "BLEU-4": 6.06,
        "count": 21
      }
    },
    "own_val_bleu": {
      "rnn_greedy": {
        "BLEU-1": 35.82,
        "BLEU-2": 22.95,
        "BLEU-3": 12.97,
        "BLEU-4": 9.11,
        "count": 10
      },
      "lstm_greedy": {
        "BLEU-1": 31.13,
        "BLEU-2": 17.82,
        "BLEU-3": 9.52,
        "BLEU-4": 5.1,
        "count": 10
      },
      "lstm_beam3": {
        "BLEU-1": 32.85,
        "BLEU-2": 19.51,
        "BLEU-3": 11.63,
        "BLEU-4": 7.06,
        "count": 10
      }
    },
    "own_avg_latency_ms": {
      "lstm_greedy": 4.882,
      "lstm_beam3": 18.994
    },
    "own_captions": [
      {
        "image_id": 1,
        "file_name": "1.jpg",
        "split": "val",
        "category": "indoor_scene",
        "difficulty": "medium",
        "lighting": "bright_indoor",
        "reference_1": "A young man wearing glasses and a denim shirt sits at a cafeteria table holding a cell phone.",
        "all_references": [
          "A young man wearing glasses and a denim shirt sits at a cafeteria table holding a cell phone.",
          "A man in a blue button-up shirt sits at a dining hall table beside a tray of food and chopsticks.",
          "A man holding a smartphone sits behind a metal dish of food in a bright dining hall.",
          "A young man with glasses holds a phone while sitting at a table with a tray of food.",
          "A man in a blue denim shirt faces the camera at a cafeteria table with other diners behind him."
        ],
        "rnn_greedy": "a man sitting at a table with a plate of food",
        "lstm_greedy": "a man is holding a plate of food at a table",
        "lstm_beam3": "a man holding a plate of food at a table",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 2,
        "file_name": "2.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "night_low_light",
        "reference_1": "Two cars drive ahead along a dark highway at night with illuminated taillights and a green exit sign.",
        "all_references": [
          "Two cars drive ahead along a dark highway at night with illuminated taillights and a green exit sign.",
          "A view from inside a car shows two vehicles driving along a highway at night.",
          "Vehicles move ahead on a dark highway seen through a car windshield with bright lane markings.",
          "A dark highway at night features yellow roadside reflectors, white lane markings, and a green sign on the right.",
          "Two cars travel along a night highway while a small screen glows on the left inside the vehicle."
        ],
        "rnn_greedy": "a picture taken from behind a large building",
        "lstm_greedy": "a night shot of a street with a night scene of a night scene",
        "lstm_beam3": "a night view of a city street with a traffic light",
        "lstm_greedy_repeat": true,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 3,
        "file_name": "3.jpg",
        "split": "val",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "night_artificial",
        "reference_1": "A group of people walks across an airport tarmac at night toward a parked white airplane.",
        "all_references": [
          "A group of people walks across an airport tarmac at night toward a parked white airplane.",
          "People carrying backpacks and pulling rolling suitcases walk toward a white commercial airplane under a dark sky.",
          "People in dark jackets walk toward boarding stairs attached to a parked airplane at night.",
          "A crowd walks across a lit airport tarmac toward a white plane with the moon above.",
          "People with luggage walk outdoors across an airport apron at night toward an aircraft."
        ],
        "rnn_greedy": "a crowd of people standing around a plane",
        "lstm_greedy": "a group of people standing around a large plane",
        "lstm_beam3": "a group of people standing in front of an airplane",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 4,
        "file_name": "4.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "daylight_covered",
        "reference_1": "A crowd of people walks down stairs toward a train station platform between two parked trains.",
        "all_references": [
          "A crowd of people walks down stairs toward a train station platform between two parked trains.",
          "People carrying backpacks descend a staircase toward a crowded platform flanked by two long trains.",
          "People walk down concrete stairs under an overhead sign showing platforms twelve and thirteen.",
          "Two trains stand parked beside a crowded station platform as people walk down the stairs.",
          "Inside a large train station, a crowd descends steps toward a platform between two trains."
        ],
        "rnn_greedy": "a crowd of people standing around a train",
        "lstm_greedy": "a group of people standing around a train station",
        "lstm_beam3": "a group of people standing around a train station",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 5,
        "file_name": "5.jpg",
        "split": "val",
        "category": "outdoor_street",
        "difficulty": "medium",
        "lighting": "overcast_daylight",
        "reference_1": "Two people ride a bicycle and an electric scooter down a road lined with green trees.",
        "all_references": [
          "Two people ride a bicycle and an electric scooter down a road lined with green trees.",
          "A road shaded by tall green trees has a cyclist, an electric scooter rider, and pedestrians walking alongside.",
          "People walk along the sides of a tree-lined street as two riders approach on a bicycle and an electric scooter.",
          "One person rides a bicycle beside another person riding a white electric scooter down a shaded road.",
          "Tall leafy trees arch over a straight road with pedestrians, parked bicycles, and two approaching riders."
        ],
        "rnn_greedy": "a group of people walking on a sidewalk with skateboards",
        "lstm_greedy": "a group of people riding skateboards down a street",
        "lstm_beam3": "a group of people riding skateboards down a street",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 6,
        "file_name": "6.jpg",
        "split": "val",
        "category": "animal_pet",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "A small brown rabbit wearing a harness attached to a leash stands upright inside a green plastic tub.",
        "all_references": [
          "A small brown rabbit wearing a harness attached to a leash stands upright inside a green plastic tub.",
          "A brown rabbit wears a patterned harness with a clipped leash inside a bright green plastic container.",
          "A tan rabbit wearing a body harness stands on its hind legs on a black cloth inside a green bin.",
          "A small rabbit in a harness leans against the edge of a green tub with a patterned leash hanging down.",
          "A furry brown rabbit wearing a harness and leash stands upright inside a green plastic basin indoors."
        ],
        "rnn_greedy": "a dog is sitting on a couch with a cat",
        "lstm_greedy": "a cat is sitting in a toy car",
        "lstm_beam3": "a cat is sitting in a toy car",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 7,
        "file_name": "7.jpg",
        "split": "val",
        "category": "indoor_event",
        "difficulty": "easy",
        "lighting": "stage_indoor",
        "reference_1": "A young man wearing glasses and a dark jacket holds a microphone and a sheet of paper in front of a dark backdrop.",
        "all_references": [
          "A young man wearing glasses and a dark jacket holds a microphone and a sheet of paper in front of a dark backdrop.",
          "A man in a navy jacket with white striped sleeves stands before a backdrop with Chinese text holding a microphone.",
          "A young man holds a microphone in one hand and a white sheet of paper in the other.",
          "A man wearing glasses stands on a stage holding a microphone and paper in front of a banner.",
          "A young man in a zip-up jacket stands facing slightly left while holding a microphone and a piece of paper."
        ],
        "rnn_greedy": "a man in a suit and tie holding a tennis racquet",
        "lstm_greedy": "a man standing next to a sign with a tie",
        "lstm_beam3": "a man with a tie standing next to a sign",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 8,
        "file_name": "8.jpg",
        "split": "val",
        "category": "indoor_object",
        "difficulty": "medium",
        "lighting": "bright_indoor",
        "reference_1": "Two red plastic shopping bags sit on a tiled floor, with the open bag filled with snacks and drinks.",
        "all_references": [
          "Two red plastic shopping bags sit on a tiled floor, with the open bag filled with snacks and drinks.",
          "A top-down view shows two red plastic bags on a white floor beside a small paper bag and cardboard box.",
          "An open red plastic bag packed with boxes and bottles sits next to another red bag on a tiled floor.",
          "Two red shopping bags rest on a tiled floor, one holding packaged snacks, cartons, and a plastic bottle.",
          "Packaged snacks and drinks fill an open red plastic bag placed beside a second red bag on the floor."
        ],
        "rnn_greedy": "a bag of luggage sitting on top of a sidewalk",
        "lstm_greedy": "a bag of luggage sitting on top of a table",
        "lstm_beam3": "a bag of luggage sitting on top of a table",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 9,
        "file_name": "9.jpg",
        "split": "test",
        "category": "indoor_portrait",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "A young man wearing glasses and a white shirt sits leaning against a beige wall with his eyes closed.",
        "all_references": [
          "A young man wearing glasses and a white shirt sits leaning against a beige wall with his eyes closed.",
          "A man sits on a dark floor leaning back against a wall with his mouth slightly open.",
          "A young man in a white t-shirt leans against a paneled wall with a light jacket over his lap.",
          "A man wearing glasses rests his head back against a beige wall with his eyes closed and mouth open.",
          "A young man sits upright against a light wall with a gray-green jacket draped across his lower body."
        ],
        "rnn_greedy": "a man in a white shirt and black tie sitting on a bed",
        "lstm_greedy": "a man laying in bed with a white shirt and a white shirt",
        "lstm_beam3": "a man laying in bed with a remote control",
        "lstm_greedy_repeat": true,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 10,
        "file_name": "10.jpg",
        "split": "val",
        "category": "indoor_workspace",
        "difficulty": "medium",
        "lighting": "bright_indoor",
        "reference_1": "A young man in a black hoodie sits in an office chair holding a phone in front of his face.",
        "all_references": [
          "A young man in a black hoodie sits in an office chair holding a phone in front of his face.",
          "A man wearing glasses sits in a cluttered room holding a smartphone up with both hands.",
          "A man in a black sweatshirt sits in a rolling chair between desks holding a cell phone.",
          "A young man sits inside a workspace surrounded by desks, boxes, cables, and a laptop while holding a phone.",
          "A man in a black hoodie with white lettering sits in a chair holding a phone over his face."
        ],
        "rnn_greedy": "a man sitting at a table with a laptop",
        "lstm_greedy": "a man sitting at a table with a laptop",
        "lstm_beam3": "a man sitting at a desk with a laptop computer",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 11,
        "file_name": "11.jpg",
        "split": "test",
        "category": "outdoor_street",
        "difficulty": "medium",
        "lighting": "sunny_daylight",
        "reference_1": "A person in a black hoodie and tan pants stands on a sidewalk carrying a white tote bag.",
        "all_references": [
          "A person in a black hoodie and tan pants stands on a sidewalk carrying a white tote bag.",
          "A back view shows a person with a hood up standing beside a street lined with yellow trees.",
          "A person holding a white canvas bag stands on a stone sidewalk next to a cracked asphalt street.",
          "A hooded person in tan cargo pants and white sneakers stands near the edge of a sunny street.",
          "A person in dark outerwear carries a white bag near yellow trees and residential buildings."
        ],
        "rnn_greedy": "a man on a skateboard in a street",
        "lstm_greedy": "a man riding a skateboard down a street next to a building",
        "lstm_beam3": "a man riding a skateboard down the side of a road",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 12,
        "file_name": "12.jpg",
        "split": "test",
        "category": "indoor_workspace",
        "difficulty": "hard",
        "lighting": "bright_indoor",
        "reference_1": "A young man in a black hoodie leans back in a chair with eyes closed while another man uses a phone.",
        "all_references": [
          "A young man in a black hoodie leans back in a chair with eyes closed while another man uses a phone.",
          "A man with his hood up leans back in an office chair beside a cluttered desk with his eyes closed.",
          "A young man sits leaning back with hands folded while another man in a gray shirt sits behind him.",
          "Two men occupy a cluttered workspace, one leaning back with eyes closed and the other sitting near a laptop.",
          "A man in a black hoodie sits tilted back in a desk chair with eyes closed beside a keyboard."
        ],
        "rnn_greedy": "a woman sitting in a chair holding a laptop",
        "lstm_greedy": "a group of people sitting at a table with laptops",
        "lstm_beam3": "a group of people sitting at a table with laptops",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 13,
        "file_name": "13.jpg",
        "split": "test",
        "category": "indoor_scene",
        "difficulty": "medium",
        "lighting": "bright_indoor",
        "reference_1": "A young man in a gray hoodie eats a wrapped flatbread at a white cafeteria table.",
        "all_references": [
          "A young man in a gray hoodie eats a wrapped flatbread at a white cafeteria table.",
          "A man wearing earphones sits at a table biting into a wrap beside a plastic cup with a straw.",
          "A young man holds a paper-wrapped sandwich with both hands while sitting in a dining hall.",
          "A man in a gray sweatshirt eats at a white table with a drink cup and a water bottle.",
          "A person wearing a hoodie and earphones bites into a wrap at a bright indoor table."
        ],
        "rnn_greedy": "a young boy sitting at a table with a plate of food",
        "lstm_greedy": "a boy is sitting at a table with a plate of food",
        "lstm_beam3": "a little boy sitting at a table with food",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 14,
        "file_name": "14.jpg",
        "split": "val",
        "category": "traffic_transport",
        "difficulty": "medium",
        "lighting": "bright_indoor",
        "reference_1": "An orange and white jet airplane sits parked inside a large metal aircraft hangar.",
        "all_references": [
          "An orange and white jet airplane sits parked inside a large metal aircraft hangar.",
          "A twin-engine plane rests on a glossy hangar floor with a tow bar attached to its nose wheel.",
          "Inside a spacious hangar, an orange and white aircraft stands on wheel chocks beneath steel beams.",
          "A side view shows a white and orange jet parked indoors near a wall labeled zone two.",
          "An orange and white jet aircraft stands on the floor of an indoor hangar."
        ],
        "rnn_greedy": "a large plane is parked on the tarmac",
        "lstm_greedy": "a large plane is parked at the airport",
        "lstm_beam3": "a large plane sitting on top of an airport tarmac",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 15,
        "file_name": "15.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "medium",
        "lighting": "night_artificial",
        "reference_1": "Two white high-speed trains stand parked beside a station platform at night as a man pulls a cart.",
        "all_references": [
          "Two white high-speed trains stand parked beside a station platform at night as a man pulls a cart.",
          "A man in a red shirt walks along a train platform pulling a small wheeled cart past a train.",
          "Two streamlined passenger trains line a lit railway platform at night behind a yellow tactile strip.",
          "A white high-speed train with a blue stripe stops at a station platform at night.",
          "People walk along a wide platform beside two parked white bullet trains at night."
        ],
        "rnn_greedy": "a train on a train track near a building",
        "lstm_greedy": "a train that is sitting on the tracks",
        "lstm_beam3": "a passenger train that is stopped at a station",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 16,
        "file_name": "16.jpg",
        "split": "test",
        "category": "outdoor_street",
        "difficulty": "hard",
        "lighting": "overcast_daylight",
        "reference_1": "A yellow city bus stops on a busy urban street beneath an arched pedestrian overpass.",
        "all_references": [
          "A yellow city bus stops on a busy urban street beneath an arched pedestrian overpass.",
          "Pedestrians walk along a city sidewalk beside a yellow bus stopped near a green traffic light.",
          "A crowded urban street shows a yellow bus, walking pedestrians, storefronts, and an elevated walkway.",
          "People walk past a yellow bus parked next to metal railings under a curved bridge.",
          "A yellow bus sits on a street framed by tall buildings, a pedestrian bridge, and a green signal."
        ],
        "rnn_greedy": "a group of people standing in front of a bus",
        "lstm_greedy": "a group of people walking down a street with a bus",
        "lstm_beam3": "a group of people walking down a city street",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 17,
        "file_name": "17.jpg",
        "split": "test",
        "category": "indoor_object",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "A light blue tray holds a pot of rice with meat, egg, and green onions beside vegetables and soup.",
        "all_references": [
          "A light blue tray holds a pot of rice with meat, egg, and green onions beside vegetables and soup.",
          "A top-down view shows a black bowl of rice with an egg, a plate of greens, and soup.",
          "Chopsticks rest in a pot of meat and rice with a fried egg on a meal tray.",
          "A meal on a plastic tray includes rice in a black pot, leafy greens, soup, and dark sauce.",
          "A bowl of soup, cooked green vegetables, dark sauce, and a pot of rice sit on a tray."
        ],
        "rnn_greedy": "a bowl of food with a spoon and a spoon",
        "lstm_greedy": "a tray of food that includes rice and vegetables",
        "lstm_beam3": "a white plate topped with meat and vegetables",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 18,
        "file_name": "18.jpg",
        "split": "val",
        "category": "traffic_transport",
        "difficulty": "medium",
        "lighting": "daylight_hazy",
        "reference_1": "A white passenger airplane sits parked at an airport gate connected to a boarding bridge.",
        "all_references": [
          "A white passenger airplane sits parked at an airport gate connected to a boarding bridge.",
          "A commercial jet stands on an airport apron with yellow hoses attached beneath the body.",
          "A ground worker stands near the engine of a white airplane parked at a glass jet bridge.",
          "A white twin-engine plane connects to an airport boarding bridge under a hazy sky.",
          "An airliner sits at a terminal gate beside orange traffic cones and yellow service hoses."
        ],
        "rnn_greedy": "a large white airplane sitting on top of an airport tarmac",
        "lstm_greedy": "a large jetliner sitting on top of an airport tarmac",
        "lstm_beam3": "a large jetliner sitting on top of an airport tarmac",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 19,
        "file_name": "19.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "overcast_daylight",
        "reference_1": "People stand and walk along a covered train station platform beside tracks with tanker railcars.",
        "all_references": [
          "People stand and walk along a covered train station platform beside tracks with tanker railcars.",
          "A crowd gathers under a white metal canopy on an outdoor railway platform next to freight cars.",
          "A man in a white shirt uses a phone on a covered station platform beside railroad tracks.",
          "Travelers with bags walk beneath a wide metal roof on a concrete platform near a hillside.",
          "A long covered platform fills with people standing and walking next to parked cylindrical train cars."
        ],
        "rnn_greedy": "a crowd of people walking across a street",
        "lstm_greedy": "a group of people standing around a train station",
        "lstm_beam3": "a crowd of people standing around a train station",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 20,
        "file_name": "20.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "daylight_covered",
        "reference_1": "Green passenger trains stand parked beside numbered platforms inside a large train station seen from above.",
        "all_references": [
          "Green passenger trains stand parked beside numbered platforms inside a large train station seen from above.",
          "An elevated indoor view through a glass railing overlooks people walking along train platforms below.",
          "Multiple green trains line platforms five through nine inside a covered railway station.",
          "People stand behind a glass railing overlooking crowded stairs and green trains parked below.",
          "Inside a sunlit station hall, platforms and green passenger trains stretch into the distance."
        ],
        "rnn_greedy": "a group of people standing in front of a building",
        "lstm_greedy": "a train station with a train going through the station",
        "lstm_beam3": "a train parked in a train station next to a loading platform",
        "lstm_greedy_repeat": true,
        "lstm_beam3_repeat": true
      },
      {
        "image_id": 21,
        "file_name": "21.jpg",
        "split": "test",
        "category": "outdoor_street",
        "difficulty": "medium",
        "lighting": "sunny_daylight",
        "reference_1": "Several yellow tower cranes rise behind a construction site below mountains while people ride scooters on a road.",
        "all_references": [
          "Several yellow tower cranes rise behind a construction site below mountains while people ride scooters on a road.",
          "People ride electric scooters along a sunny tree-lined road past a walled site with tall cranes.",
          "Multiple construction cranes stand against green mountains and a blue sky with scattered clouds.",
          "A wide road bordered by grass and trees leads past cranes rising over distant mountains.",
          "Riders travel on scooters down a paved street beside a long white wall and tower cranes."
        ],
        "rnn_greedy": "a street with a traffic light and a building",
        "lstm_greedy": "a street sign on a pole on a street",
        "lstm_beam3": "a street sign that is on the side of a road",
        "lstm_greedy_repeat": true,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 22,
        "file_name": "22.jpg",
        "split": "val",
        "category": "outdoor_landscape",
        "difficulty": "easy",
        "lighting": "sunny_daylight",
        "reference_1": "A multi-story building, flowering trees, and distant mountains reflect in calm lake water under a blue sky.",
        "all_references": [
          "A multi-story building, flowering trees, and distant mountains reflect in calm lake water under a blue sky.",
          "Still water mirrors modern buildings and a mountain range beneath a clear blue sky.",
          "A wide scenic view shows a lake bordered by trees, buildings, and rocky peaks.",
          "A white building sits beside a calm lake with steep mountains rising in the background.",
          "Clear blue sky stretches above mountains and waterfront buildings reflected on a smooth lake."
        ],
        "rnn_greedy": "a view of a river with a bridge and a lake",
        "lstm_greedy": "a large body of water with a bridge in the background",
        "lstm_beam3": "a large body of water with a bridge in the background",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 23,
        "file_name": "23.jpg",
        "split": "test",
        "category": "animal_pet",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "A small brown rabbit sits on top of a white washing machine facing the camera.",
        "all_references": [
          "A small brown rabbit sits on top of a white washing machine facing the camera.",
          "A fluffy tan rabbit rests on a white appliance beside a small instruction sticker.",
          "A brown pet rabbit sits upright with both ears raised on a flat white surface.",
          "A close-up view shows a small brown rabbit perched on top of a washing machine indoors.",
          "A furry rabbit with upright ears looks forward while sitting on a white machine."
        ],
        "rnn_greedy": "a toy turtle is sitting on a table",
        "lstm_greedy": "a small white and orange cat sitting on a table",
        "lstm_beam3": "a small brown and white cat sitting on top of a table",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 24,
        "file_name": "24.jpg",
        "split": "test",
        "category": "indoor_event",
        "difficulty": "medium",
        "lighting": "stage_indoor",
        "reference_1": "A young person in a white hoodie stands on a stage playing an acoustic guitar behind a microphone.",
        "all_references": [
          "A young person in a white hoodie stands on a stage playing an acoustic guitar behind a microphone.",
          "A performer wears a white sweatshirt and dark pants while holding a wooden guitar before a blue backdrop.",
          "A person plays a guitar on stage standing directly behind a microphone on a stand.",
          "A guitarist in a white hoodie stands in front of a bright blue stage background.",
          "A young performer holds an acoustic guitar with a strap next to a standing microphone."
        ],
        "rnn_greedy": "a group of people standing around a fire hydrant",
        "lstm_greedy": "a man and a woman are holding a guitar",
        "lstm_beam3": "a man holding a guitar and a guitar on top of a table",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": true
      },
      {
        "image_id": 25,
        "file_name": "25.jpg",
        "split": "test",
        "category": "animal_pet",
        "difficulty": "medium",
        "lighting": "overcast_daylight",
        "reference_1": "A man in a red-brimmed hat walks on a road beside a large white yak wearing red cloth.",
        "all_references": [
          "A man in a red-brimmed hat walks on a road beside a large white yak wearing red cloth.",
          "A decorated white yak walks along a paved road next to a man holding its lead.",
          "A man walks beside a white yak adorned with pink horn ornaments near a river and hillside.",
          "A shaggy white yak wearing a red cover walks along a road with yellow center lines.",
          "A person leads a white yak across a paved mountain road beside a metal guardrail."
        ],
        "rnn_greedy": "a man on a horse and a cow in a field",
        "lstm_greedy": "a man riding a white horse down a street",
        "lstm_beam3": "a man riding a white horse down a street",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 26,
        "file_name": "26.jpg",
        "split": "test",
        "category": "animal_pet",
        "difficulty": "easy",
        "lighting": "night_low_light",
        "reference_1": "A white cat with blue eyes and a pink nose lies on a dark surface looking at the camera.",
        "all_references": [
          "A white cat with blue eyes and a pink nose lies on a dark surface looking at the camera.",
          "A close-up shows a white cat resting in low light with wide dark pupils.",
          "A white cat lies against a dark background facing directly toward the camera.",
          "A fluffy white cat with long whiskers rests on a black surface indoors.",
          "A white cat looks straight ahead while lying on a dark seat in dim light."
        ],
        "rnn_greedy": "a cat sitting on a car hood next to a car",
        "lstm_greedy": "a cat sitting in a car looking out the window",
        "lstm_beam3": "a cat sitting in a car looking out the window",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 27,
        "file_name": "27.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "medium",
        "lighting": "sunny_daylight",
        "reference_1": "A green and blue city bus sits beside bushes and a tree on a sunny street.",
        "all_references": [
          "A green and blue city bus sits beside bushes and a tree on a sunny street.",
          "A bus parks along a city sidewalk next to a large billboard and tall apartment buildings.",
          "A blue and green public bus stands on a paved street behind a leafy tree trunk.",
          "Urban buildings rise behind a green city bus and a dark car moving past on the right.",
          "A city bus sits on a sunlit road beside a scooter, shrubs, and residential buildings."
        ],
        "rnn_greedy": "a bus is parked in front of a building",
        "lstm_greedy": "a city street with a bus and a car driving down it",
        "lstm_beam3": "a city street filled with lots of traffic",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 28,
        "file_name": "28.jpg",
        "split": "test",
        "category": "outdoor_nature",
        "difficulty": "medium",
        "lighting": "overcast_daylight",
        "reference_1": "Clusters of purple and green grapes hang from leafy vines beneath a wooden trellis.",
        "all_references": [
          "Clusters of purple and green grapes hang from leafy vines beneath a wooden trellis.",
          "Ripe dark grapes and green bunches grow on twisted vines beside wire mesh fencing.",
          "Green leaves shade hanging bunches of purple and green grapes next to a small hanging pouch.",
          "Several clusters of grapes hang from overhead vines supported by thin wires and concrete posts.",
          "Purple and green grapes grow under a canopy of green leaves inside a fenced garden."
        ],
        "rnn_greedy": "a plant in a garden with a bunch of leaves",
        "lstm_greedy": "a bunch of plants that are in a tree",
        "lstm_beam3": "a bunch of unripe bananas hanging from a tree",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 29,
        "file_name": "29.jpg",
        "split": "test",
        "category": "indoor_workspace",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "A young man wearing glasses and earphones sits at a desk looking at a laptop screen.",
        "all_references": [
          "A young man wearing glasses and earphones sits at a desk looking at a laptop screen.",
          "A man in a cream hoodie uses a white mouse beside a keyboard and a laptop on a stand.",
          "A young man sits at a wooden desk with a red cup, keyboard, and open laptop displaying red slides.",
          "A man wearing wired earphones rests his hand on a mouse while looking toward a laptop.",
          "An indoor desk holds a raised laptop, mechanical keyboard, paper cup, and mouse as a man looks on."
        ],
        "rnn_greedy": "a woman sitting at a desk with a laptop",
        "lstm_greedy": "a man sitting at a desk with a laptop computer",
        "lstm_beam3": "a man sitting in front of a laptop computer",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 30,
        "file_name": "30.jpg",
        "split": "test",
        "category": "indoor_portrait",
        "difficulty": "easy",
        "lighting": "bright_indoor",
        "reference_1": "Two men in dark suits and red ties stand side by side before flags and a framed painting.",
        "all_references": [
          "Two men in dark suits and red ties stand side by side before flags and a framed painting.",
          "An older man smiles with a thumbs up beside a younger man wearing glasses in a dark suit.",
          "Two suited men pose indoors in front of a gold-framed painting and two standing flags.",
          "A smiling man in a blue suit gives a thumbs up next to a serious man in glasses.",
          "Two men wearing white shirts and red ties stand together inside a formal room with flags."
        ],
        "rnn_greedy": "two men in suits and ties standing in front of a building",
        "lstm_greedy": "a man and a woman are standing next to each other",
        "lstm_beam3": "a couple of men standing next to each other",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      },
      {
        "image_id": 31,
        "file_name": "31.jpg",
        "split": "test",
        "category": "traffic_transport",
        "difficulty": "hard",
        "lighting": "sunny_daylight",
        "reference_1": "A group of people stands beside the open door of a parked white and blue coach bus.",
        "all_references": [
          "A group of people stands beside the open door of a parked white and blue coach bus.",
          "Several people gather outside a large bus while a man in a dark uniform holds a metal box.",
          "People stand on a paved sidewalk next to a tour bus parked beneath green and orange trees.",
          "A man wearing a dark cap and uniform interacts with a small group outside a bus door.",
          "Passengers gather beside a white coach bus parked near trees and a white scooter."
        ],
        "rnn_greedy": "a group of people standing outside of a bus",
        "lstm_greedy": "a group of people standing around a bus",
        "lstm_beam3": "a group of people standing next to a bus",
        "lstm_greedy_repeat": false,
        "lstm_beam3_repeat": false
      }
    ],
    "attention": {
      "subset": {
        "train_images": 8000,
        "val_images": 1000,
        "test_images": 1000,
        "epochs": 8,
        "seed": 42
      },
      "no_attention": {
        "name": "lstm_no_attn",
        "param_count": 15939148,
        "best_epoch": 5,
        "best_val_loss": 2.828,
        "best_val_acc": 45.01,
        "avg_epoch_time_sec": 11.23,
        "inference_ms_per_image": 5.48,
        "test_bleu": {
          "BLEU-1": 66.34,
          "BLEU-2": 47.97,
          "BLEU-3": 33.16,
          "BLEU-4": 22.63,
          "count": 1000
        }
      },
      "spatial_attention": {
        "name": "lstm_spatial_attn",
        "param_count": 21840205,
        "best_epoch": 5,
        "best_val_loss": 2.8682,
        "best_val_acc": 44.11,
        "avg_epoch_time_sec": 39.85,
        "inference_ms_per_image": 7.209,
        "test_bleu": {
          "BLEU-1": 66.1,
          "BLEU-2": 48.43,
          "BLEU-3": 34.28,
          "BLEU-4": 23.78,
          "count": 1000
        }
      }
    },
    "bptt": {
      "float64_max_err": 6.217248937900877e-15,
      "float64_num_err": 3.3636347041010595e-09,
      "float32_max_err": 2.86102294921875e-06,
      "rnn_sv": 7.86,
      "lstm_sv": 39.2436,
      "decay_table": [
        {
          "T": 5,
          "rnn_dh0_norm": 380.2554931640625,
          "lstm_dh0_norm": 124.9119873046875,
          "lstm_dc0_norm": 28.78171730041504,
          "rnn_dh0_rel": 1.0,
          "lstm_dh0_rel": 1.0,
          "lstm_dc0_rel": 1.0
        },
        {
          "T": 10,
          "rnn_dh0_norm": 685.3585815429688,
          "lstm_dh0_norm": 43.626441955566406,
          "lstm_dc0_norm": 22.66527557373047,
          "rnn_dh0_rel": 1.802363394780121,
          "lstm_dh0_rel": 0.349257448359636,
          "lstm_dc0_rel": 0.7874886455577698
        },
        {
          "T": 15,
          "rnn_dh0_norm": 1422.0748291015625,
          "lstm_dh0_norm": 43.26545333862305,
          "lstm_dc0_norm": 22.87898826599121,
          "rnn_dh0_rel": 3.739787733948668,
          "lstm_dh0_rel": 0.3463675046101796,
          "lstm_dc0_rel": 0.7949139388448268
        },
        {
          "T": 20,
          "rnn_dh0_norm": 877.2501831054688,
          "lstm_dh0_norm": 40.34756851196289,
          "lstm_dc0_norm": 21.196117401123047,
          "rnn_dh0_rel": 2.30700199964495,
          "lstm_dh0_rel": 0.32300797851807767,
          "lstm_dc0_rel": 0.7364438049295062
        },
        {
          "T": 25,
          "rnn_dh0_norm": 1486.8709716796875,
          "lstm_dh0_norm": 51.9453239440918,
          "lstm_dc0_norm": 25.34086036682129,
          "rnn_dh0_rel": 3.9101893290419136,
          "lstm_dh0_rel": 0.41585539598682275,
          "lstm_dc0_rel": 0.8804499086111123
        },
        {
          "T": 30,
          "rnn_dh0_norm": 1924.5570068359375,
          "lstm_dh0_norm": 41.1198844909668,
          "lstm_dc0_norm": 21.407421112060547,
          "rnn_dh0_rel": 5.061220788217729,
          "lstm_dh0_rel": 0.3291908597264285,
          "lstm_dc0_rel": 0.7437853998987005
        },
        {
          "T": 40,
          "rnn_dh0_norm": 1359.657470703125,
          "lstm_dh0_norm": 55.23851776123047,
          "lstm_dc0_norm": 30.653053283691406,
          "rnn_dh0_rel": 3.5756418911652545,
          "lstm_dh0_rel": 0.4422195095374771,
          "lstm_dc0_rel": 1.0650182184663937
        },
        {
          "T": 50,
          "rnn_dh0_norm": 1337.3585205078125,
          "lstm_dh0_norm": 74.64643859863281,
          "lstm_dc0_norm": 40.44902420043945,
          "rnn_dh0_rel": 3.516999871270248,
          "lstm_dh0_rel": 0.5975922744432359,
          "lstm_dc0_rel": 1.405372159633302
        }
      ]
    }
  }
};
