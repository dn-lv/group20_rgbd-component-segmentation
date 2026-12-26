auto_scale_lr = dict(base_batch_size=16, enable=False)
backend_args = None
batch_augments = [
    dict(
        _scope_='mmdet',
        img_pad_value=0,
        mask_pad_value=0,
        pad_mask=True,
        pad_seg=False,
        size=(
            1024,
            1024,
        ),
        type='BatchFixedSizePad'),
]
custom_hooks = []
custom_imports = dict(
    allow_failed_imports=False,
    imports=[
        'rgbd',
        'small_target',
        'rgbd.geometry_data',
        'rgbd.gated_backbone',
        'small_target.fullscene',
        'rgbd.quality_fusion',
        'small_target.point_head',
    ])
data_preprocessor = dict(
    _scope_='mmdet',
    batch_augments=[
        dict(
            img_pad_value=0,
            mask_pad_value=0,
            pad_mask=True,
            pad_seg=False,
            size=(
                1024,
                1024,
            ),
            type='BatchFixedSizePad'),
    ],
    bgr_to_rgb=True,
    mask_pad_value=0,
    mean=[
        123.675,
        116.28,
        103.53,
    ],
    pad_mask=True,
    pad_seg=False,
    pad_size_divisor=32,
    seg_pad_value=255,
    std=[
        58.395,
        57.12,
        57.375,
    ],
    type='DetDataPreprocessor')
data_root = '/data/lvdn/segmentation/submission_package_final_20261105/examples/'
dataset_type = 'CocoDataset'
default_hooks = dict(
    checkpoint=dict(
        _scope_='mmdet',
        by_epoch=True,
        interval=1,
        max_keep_ckpts=3,
        rule='greater',
        save_best='coco/segm_mAP_s',
        save_last=True,
        type='CheckpointHook'),
    logger=dict(_scope_='mmdet', interval=20, type='LoggerHook'),
    param_scheduler=dict(_scope_='mmdet', type='ParamSchedulerHook'),
    sampler_seed=dict(_scope_='mmdet', type='DistSamplerSeedHook'),
    timer=dict(_scope_='mmdet', type='IterTimerHook'),
    visualization=dict(_scope_='mmdet', type='DetVisualizationHook'))
default_scope = 'mmdet'
dynamic_intervals = [
    (
        365001,
        368750,
    ),
]
embed_multi = dict(decay_mult=0.0, lr_mult=1.0)
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
image_size = (
    1024,
    1024,
)
interval = 5000
launcher = 'none'
load_from = '/data/lvdn/segmentation/submission_package_final_20261105/weights/improved_rgbd.pth'
log_level = 'INFO'
log_processor = dict(
    _scope_='mmdet', by_epoch=True, type='LogProcessor', window_size=20)
max_iters = 368750
metainfo = dict(
    classes=('component', ), palette=[
        (
            30,
            200,
            80,
        ),
    ])
model = dict(
    _scope_='mmdet',
    backbone=dict(
        depth=50,
        depth_widths=(
            32,
            48,
            64,
            96,
        ),
        frozen_stages=-1,
        in_channels=3,
        init_cfg=None,
        norm_cfg=dict(requires_grad=False, type='BN'),
        norm_eval=True,
        num_stages=4,
        out_indices=(
            0,
            1,
            2,
            3,
        ),
        style='pytorch',
        type='GeometryGatedResNet',
        with_cp=True),
    data_preprocessor=dict(
        batch_augments=[
            dict(
                img_pad_value=0,
                mask_pad_value=0,
                pad_mask=True,
                pad_seg=False,
                size=(
                    1024,
                    1024,
                ),
                type='BatchFixedSizePad'),
        ],
        bgr_to_rgb=False,
        mask_pad_value=0,
        mean=[
            123.675,
            116.28,
            103.53,
            0.0,
            0.0,
        ],
        non_blocking=True,
        pad_mask=True,
        pad_seg=False,
        pad_size_divisor=32,
        seg_pad_value=255,
        std=[
            58.395,
            57.12,
            57.375,
            1.0,
            1.0,
        ],
        type='GeometryRGBDDataPreprocessor'),
    init_cfg=None,
    panoptic_fusion_head=dict(
        init_cfg=None,
        loss_panoptic=None,
        num_stuff_classes=0,
        num_things_classes=1,
        type='QualityRankMaskFormerFusionHead'),
    panoptic_head=dict(
        boundary_points=256,
        enforce_decoder_input_project=False,
        feat_channels=256,
        in_channels=[
            256,
            512,
            1024,
            2048,
        ],
        local_bce_weight=0.5,
        local_dice_weight=0.5,
        local_margin=8,
        local_points=512,
        loss_cls=dict(
            class_weight=[
                1.0,
                0.1,
            ],
            loss_weight=2.0,
            reduction='mean',
            type='CrossEntropyLoss',
            use_sigmoid=False),
        loss_dice=dict(
            activate=True,
            eps=1.0,
            loss_weight=5.0,
            naive_dice=True,
            reduction='mean',
            type='DiceLoss',
            use_sigmoid=True),
        loss_mask=dict(
            loss_weight=5.0,
            reduction='mean',
            type='CrossEntropyLoss',
            use_sigmoid=True),
        num_queries=200,
        num_stuff_classes=0,
        num_things_classes=1,
        num_transformer_feat_level=3,
        out_channels=256,
        pixel_decoder=dict(
            act_cfg=dict(type='ReLU'),
            encoder=dict(
                layer_cfg=dict(
                    ffn_cfg=dict(
                        act_cfg=dict(inplace=True, type='ReLU'),
                        embed_dims=256,
                        feedforward_channels=1024,
                        ffn_drop=0.0,
                        num_fcs=2),
                    self_attn_cfg=dict(
                        batch_first=True,
                        dropout=0.0,
                        embed_dims=256,
                        num_heads=8,
                        num_levels=3,
                        num_points=4)),
                num_layers=6),
            norm_cfg=dict(num_groups=32, type='GN'),
            num_outs=3,
            positional_encoding=dict(normalize=True, num_feats=128),
            type='MSDeformAttnPixelDecoder'),
        positional_encoding=dict(normalize=True, num_feats=128),
        small_area=1024,
        strides=[
            4,
            8,
            16,
            32,
        ],
        transformer_decoder=dict(
            init_cfg=None,
            layer_cfg=dict(
                cross_attn_cfg=dict(
                    batch_first=True, dropout=0.0, embed_dims=256,
                    num_heads=8),
                ffn_cfg=dict(
                    act_cfg=dict(inplace=True, type='ReLU'),
                    embed_dims=256,
                    feedforward_channels=2048,
                    ffn_drop=0.0,
                    num_fcs=2),
                self_attn_cfg=dict(
                    batch_first=True, dropout=0.0, embed_dims=256,
                    num_heads=8)),
            num_layers=9,
            return_intermediate=True),
        type='SmallMaskPointHead'),
    test_cfg=dict(
        filter_low_score=True,
        instance_on=True,
        iou_thr=0.8,
        max_per_image=100,
        panoptic_on=False,
        semantic_on=False),
    train_cfg=dict(
        assigner=dict(
            match_costs=[
                dict(type='ClassificationCost', weight=2.0),
                dict(
                    type='CrossEntropyLossCost', use_sigmoid=True, weight=5.0),
                dict(eps=1.0, pred_act=True, type='DiceCost', weight=5.0),
            ],
            type='HungarianAssigner'),
        importance_sample_ratio=0.75,
        num_points=12544,
        oversample_ratio=3.0,
        sampler=dict(type='MaskPseudoSampler')),
    type='Mask2Former')
num_classes = 80
num_stuff_classes = 0
num_things_classes = 80
optim_wrapper = dict(
    _scope_='mmdet',
    accumulative_counts=2,
    clip_grad=dict(max_norm=0.01, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ),
        eps=1e-08,
        lr=3e-06,
        type='AdamW',
        weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys=dict({
            'backbone': dict(decay_mult=1.0, lr_mult=1.0),
            'backbone.depth_': dict(decay_mult=1.0, lr_mult=1.0),
            'backbone.fusion_': dict(decay_mult=0.0, lr_mult=1.0),
            'level_embed': dict(decay_mult=0.0, lr_mult=1.0),
            'query_embed': dict(decay_mult=0.0, lr_mult=1.0),
            'query_feat': dict(decay_mult=0.0, lr_mult=1.0)
        }),
        norm_decay_mult=0.0),
    type='OptimWrapper')
param_scheduler = [
    dict(begin=0, by_epoch=False, end=200, start_factor=0.2, type='LinearLR'),
    dict(
        T_max=6,
        begin=0,
        by_epoch=True,
        end=6,
        eta_min=3e-07,
        type='CosineAnnealingLR'),
]
randomness = dict(seed=42)
resume = False
stats_file = '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json'
test_cfg = dict(_scope_='mmdet', type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples/annotations/val.json',
        data_prefix=dict(img=''),
        data_root=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples',
        metainfo=dict(classes=('component', ), palette=[
            (
                30,
                200,
                80,
            ),
        ]),
        pipeline=[
            dict(
                data_root=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples',
                stats_file=
                '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json',
                test_metadata=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json',
                type='LoadGeometryRGBDImage'),
            dict(keep_ratio=True, scale=(
                1792,
                1792,
            ), type='Resize'),
            dict(type='FinalizeRGBDValidity'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackDetInputs'),
        ],
        test_mode=True,
        type='RGBDCocoDataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(_scope_='mmdet', shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    _scope_='mmdet',
    ann_file=
    '/data/lvdn/segmentation/submission_package_final_20261105/examples/annotations/val.json',
    backend_args=None,
    format_only=False,
    metric=[
        'segm',
    ],
    proposal_nums=(
        1,
        10,
        100,
    ),
    type='CocoMetric')
test_metadata = '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json'
test_pipeline = [
    dict(
        data_root=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples',
        stats_file=
        '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json',
        test_metadata=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json',
        type='LoadGeometryRGBDImage'),
    dict(keep_ratio=True, scale=(
        1792,
        1792,
    ), type='Resize'),
    dict(type='FinalizeRGBDValidity'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='PackDetInputs'),
]
train_cfg = dict(max_epochs=6, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_sampler=dict(_scope_='mmdet', type='AspectRatioBatchSampler'),
    batch_size=1,
    dataset=dict(
        ann_file=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples/annotations/train.json',
        data_prefix=dict(img=''),
        data_root=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples',
        filter_cfg=dict(filter_empty_gt=True),
        metainfo=dict(classes=('component', ), palette=[
            (
                30,
                200,
                80,
            ),
        ]),
        pipeline=[
            dict(
                data_root=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples',
                stats_file=
                '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json',
                test_metadata=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json',
                type='LoadGeometryRGBDImage'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(
                brightness=0.1,
                contrast=0.1,
                probability=0.5,
                saturation=0.1,
                type='RGBOnlyColorJitter'),
            dict(keep_ratio=True, scale=(
                1024,
                1024,
            ), type='Resize'),
            dict(
                direction=[
                    'horizontal',
                    'vertical',
                ],
                prob=0.5,
                type='RandomFlip'),
            dict(type='FinalizeRGBDValidity'),
            dict(
                by_box=False,
                by_mask=True,
                min_gt_mask_area=1,
                type='FilterAnnotations'),
            dict(type='PackDetInputs'),
        ],
        test_mode=False,
        type='RGBDCocoDataset'),
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(_scope_='mmdet', shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(
        data_root=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples',
        stats_file=
        '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json',
        test_metadata=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json',
        type='LoadGeometryRGBDImage'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(
        brightness=0.1,
        contrast=0.1,
        probability=0.5,
        saturation=0.1,
        type='RGBOnlyColorJitter'),
    dict(keep_ratio=True, scale=(
        1024,
        1024,
    ), type='Resize'),
    dict(direction=[
        'horizontal',
        'vertical',
    ], prob=0.5, type='RandomFlip'),
    dict(type='FinalizeRGBDValidity'),
    dict(
        by_box=False,
        by_mask=True,
        min_gt_mask_area=1,
        type='FilterAnnotations'),
    dict(type='PackDetInputs'),
]
val_cfg = dict(_scope_='mmdet', type='ValLoop')
val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples/annotations/val.json',
        data_prefix=dict(img=''),
        data_root=
        '/data/lvdn/segmentation/submission_package_final_20261105/examples',
        metainfo=dict(classes=('component', ), palette=[
            (
                30,
                200,
                80,
            ),
        ]),
        pipeline=[
            dict(
                data_root=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples',
                stats_file=
                '/data/lvdn/segmentation/submission_package_final_20261105/assets/depth_stats.json',
                test_metadata=
                '/data/lvdn/segmentation/submission_package_final_20261105/examples/test_images.json',
                type='LoadGeometryRGBDImage'),
            dict(keep_ratio=True, scale=(
                1792,
                1792,
            ), type='Resize'),
            dict(type='FinalizeRGBDValidity'),
            dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='PackDetInputs'),
        ],
        test_mode=True,
        type='RGBDCocoDataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(_scope_='mmdet', shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    _scope_='mmdet',
    ann_file=
    '/data/lvdn/segmentation/submission_package_final_20261105/examples/annotations/val.json',
    backend_args=None,
    format_only=False,
    metric=[
        'segm',
    ],
    proposal_nums=(
        1,
        10,
        100,
    ),
    type='CocoMetric')
vis_backends = [
    dict(_scope_='mmdet', type='LocalVisBackend'),
]
visualizer = dict(
    _scope_='mmdet',
    name='visualizer',
    type='DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = '/data/lvdn/segmentation/submission_package_final_20261105/results/verification/example_evaluate'
