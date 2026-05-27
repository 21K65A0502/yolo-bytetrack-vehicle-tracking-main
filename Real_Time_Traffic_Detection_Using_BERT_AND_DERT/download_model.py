"""
download_model.py  (v2 — fixed URLs)
─────────────────────────────────────────────────────────────────────────────
Downloads / writes the SSD MobileNet V3 COCO model files needed by
traffic_detection.py.

  • The .pbtxt config is EMBEDDED (no network needed for it)
  • The frozen graph (~67 MB) is tried from multiple URLs

Run once:
    python download_model.py
─────────────────────────────────────────────────────────────────────────────
"""

import os, sys, tarfile, urllib.request, ssl

# ─────────────────────────────────────────────────────────────────────────────
#  OUTPUT FILE NAMES  (must match traffic_detection.py → CFG)
# ─────────────────────────────────────────────────────────────────────────────
PBTXT_DST  = "ssd_mobilenet_v3.pbtxt"
PB_DST     = "frozen_inference_graph.pb"
TAR_DST    = "ssd_mobilenet_v3.tar.gz"
PB_IN_TAR  = "ssd_mobilenet_v3_large_coco_2020_01_14/frozen_inference_graph.pb"

TAR_URLS = [
    "http://download.tensorflow.org/models/object_detection/"
    "ssd_mobilenet_v3_large_coco_2020_01_14.tar.gz",
]

PB_MIN  = 15_000_000
TAR_MIN = 10_000_000


# ─────────────────────────────────────────────────────────────────────────────
#  PBTXT — embedded directly so no HTTP request is needed
# ─────────────────────────────────────────────────────────────────────────────
REAL_PBTXT = """\
model {
  ssd {
    num_classes: 90
    image_resizer {
      fixed_shape_resizer {
        height: 320
        width: 320
      }
    }
    feature_extractor {
      type: "ssd_mobilenet_v3_large"
      depth_multiplier: 1.0
      min_depth: 16
      conv_hyperparams {
        regularizer {
          l2_regularizer {
            weight: 3.99999989e-05
          }
        }
        initializer {
          truncated_normal_initializer {
            mean: 0.0
            stddev: 0.0299999993
          }
        }
        activation: RELU_6
        batch_norm {
          decay: 0.99900001
          center: true
          scale: true
          epsilon: 0.00100000005
          train: false
        }
      }
      use_depthwise: true
      override_base_feature_extractor_hyperparams: true
    }
    box_coder {
      faster_rcnn_box_coder {
        y_scale: 10.0
        x_scale: 10.0
        height_scale: 5.0
        width_scale: 5.0
      }
    }
    matcher {
      argmax_matcher {
        matched_threshold: 0.5
        unmatched_threshold: 0.5
        ignore_thresholds: false
        negatives_lower_than_unmatched: true
        force_match_for_each_row: true
        use_matmul_gather: true
      }
    }
    similarity_calculator {
      iou_similarity {
      }
    }
    box_predictor {
      convolutional_box_predictor {
        conv_hyperparams {
          regularizer {
            l2_regularizer {
              weight: 3.99999989e-05
            }
          }
          initializer {
            random_normal_initializer {
              mean: 0.0
              stddev: 0.00999999978
            }
          }
          activation: RELU_6
          batch_norm {
            decay: 0.99900001
            center: true
            scale: true
            epsilon: 0.00100000005
            train: false
          }
        }
        min_depth: 0
        max_depth: 0
        num_layers_before_predictor: 0
        use_dropout: false
        dropout_keep_probability: 0.800000012
        kernel_size: 3
        box_code_size: 4
        apply_sigmoid_to_scores: false
        class_prediction_bias_init: -4.59999990463
        use_depthwise: true
      }
    }
    anchor_generator {
      ssd_anchor_generator {
        num_layers: 6
        min_scale: 0.20000000298
        max_scale: 0.949999988079
        aspect_ratios: 1.0
        aspect_ratios: 2.0
        aspect_ratios: 0.5
        aspect_ratios: 3.0
        aspect_ratios: 0.333299994469
      }
    }
    post_processing {
      batch_non_max_suppression {
        score_threshold: 9.99999993922e-09
        iou_threshold: 0.600000023842
        max_detections_per_class: 100
        max_total_detections: 100
        use_static_shapes: false
      }
      score_converter: SIGMOID
    }
    normalize_loss_by_num_matches: true
    loss {
      localization_loss {
        weighted_smooth_l1 {
          delta: 1.0
        }
      }
      classification_loss {
        weighted_sigmoid_focal {
          gamma: 2.0
          alpha: 0.25
        }
      }
      classification_weight: 1.0
      localization_weight: 1.0
    }
    encode_background_as_zeros: true
    normalize_loc_loss_by_codesize: true
    inplace_batchnorm_update: true
    freeze_batchnorm: true
  }
}
train_config {
  batch_size: 128
  data_augmentation_options {
    random_horizontal_flip {
    }
  }
  data_augmentation_options {
    random_crop_image {
      min_object_covered: 0.0
      min_aspect_ratio: 0.75
      max_aspect_ratio: 3.0
      min_area: 0.75
      max_area: 1.0
      overlap_thresh: 0.0
    }
  }
  sync_replicas: true
  optimizer {
    momentum_optimizer {
      learning_rate {
        cosine_decay_learning_rate {
          learning_rate_base: 0.0799999982119
          total_steps: 400000
          warmup_learning_rate: 0.0266666691750
          warmup_steps: 2000
        }
      }
      momentum_optimizer_value: 0.899999976158
    }
    use_moving_average: false
  }
  fine_tune_checkpoint: "PATH_TO_BE_CONFIGURED"
  fine_tune_checkpoint_type: "detection"
  num_steps: 400000
  startup_delay_steps: 0.0
  replicas_to_aggregate: 8
  max_number_of_boxes: 100
  unpad_groundtruth_tensors: false
  fine_tune_checkpoint_version: V2
}
train_input_reader {
  label_map_path: "PATH_TO_BE_CONFIGURED/mscoco_label_map.pbtxt"
  tf_record_input_reader {
    input_path: "PATH_TO_BE_CONFIGURED"
  }
}
eval_config {
  metrics_set: "coco_detection_metrics"
  use_moving_averages: false
}
eval_input_reader {
  label_map_path: "PATH_TO_BE_CONFIGURED/mscoco_label_map.pbtxt"
  shuffle: false
  num_epochs: 1
  tf_record_input_reader {
    input_path: "PATH_TO_BE_CONFIGURED"
  }
}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        mb  = downloaded / 1_048_576
        tot = total_size / 1_048_576
        sys.stdout.write(f"\r  [{bar}] {pct:5.1f}%  {mb:.1f}/{tot:.1f} MB  ")
        sys.stdout.flush()
    else:
        mb = downloaded / 1_048_576
        sys.stdout.write(f"\r  Downloaded {mb:.1f} MB …")
        sys.stdout.flush()


def _already_ok(path, min_size=1):
    return os.path.isfile(path) and os.path.getsize(path) >= min_size


def _try_download(urls, dest, label):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode    = ssl.CERT_NONE

    for idx, url in enumerate(urls, 1):
        try:
            print(f"\n▶  [{idx}/{len(urls)}] Downloading {label}")
            print(f"   {url}")
            opener = urllib.request.build_opener(
                urllib.request.HTTPSHandler(context=ctx))
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, dest, reporthook=_progress_hook)
            print()
            return   # success
        except Exception as exc:
            print(f"\n   [WARN] Failed: {exc}")
            if os.path.isfile(dest):
                os.remove(dest)

    raise RuntimeError(
        f"All download attempts failed for '{label}'.\n"
        "Please check your internet connection.\n"
        f"Manual URL: {urls[0]}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("═" * 62)
    print("  SSD MobileNet V3 — COCO Model Setup  (v2 — fixed)")
    print("═" * 62)

    # ── Step 1 : Write pbtxt (no download) ───────────────────────────────────
    if _already_ok(PBTXT_DST, 100):
        print(f"\n✔  {PBTXT_DST} already exists — skipping.")
    else:
        print(f"\n▶  Writing embedded config → {PBTXT_DST} …", end=" ")
        with open(PBTXT_DST, "w") as fh:
            fh.write(REAL_PBTXT)
        print(f"done  ({os.path.getsize(PBTXT_DST)} bytes)")

    # ── Step 2 : Frozen graph ─────────────────────────────────────────────────
    if _already_ok(PB_DST, PB_MIN):
        print(f"✔  {PB_DST} already exists — skipping.\n")
    else:
        if not _already_ok(TAR_DST, TAR_MIN):
            _try_download(TAR_URLS, TAR_DST, "frozen graph  (~67 MB .tar.gz)")
        else:
            print(f"\n✔  Archive already cached — extracting.")

        print(f"\n▶  Extracting {PB_IN_TAR} …", end=" ")
        with tarfile.open(TAR_DST, "r:gz") as tar:
            member      = tar.getmember(PB_IN_TAR)
            member.name = PB_DST
            tar.extract(member, path=".")
        print("done.")

        os.remove(TAR_DST)
        print(f"   {TAR_DST} cleaned up.")

    # ── Step 3 : Verify ───────────────────────────────────────────────────────
    pbtxt_ok = _already_ok(PBTXT_DST, 100)
    pb_ok    = _already_ok(PB_DST, PB_MIN)
    print()

    if pbtxt_ok and pb_ok:
        pb_mb = os.path.getsize(PB_DST) / 1_048_576
        print("═" * 62)
        print(f"  ✔  {PBTXT_DST}  ({os.path.getsize(PBTXT_DST)//1024} KB)")
        print(f"  ✔  {PB_DST}     ({pb_mb:.1f} MB)")
        print("═" * 62)
        print("\n  Setup complete.  Run the detector:\n")
        print("      python traffic_detection.py\n")
    else:
        if not pbtxt_ok:
            print(f"  [ERROR] {PBTXT_DST} is missing.")
        if not pb_ok:
            print(f"  [ERROR] {PB_DST} is missing or incomplete.")
        print("\n  Manual fallback:")
        print(f"    1.  Download  {TAR_URLS[0]}")
        print(f"    2.  Save as   {TAR_DST}  in this folder")
        print( "    3.  Re-run    python download_model.py\n")
        sys.exit(1)


if __name__ == "__main__":
    main()