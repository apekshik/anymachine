import bpy
print('INS objects', len(bpy.data.objects), {o.type for o in bpy.data.objects})
print('INS cams', [o.name for o in bpy.data.objects if o.type in ('CAMERA','LIGHT')])
print('INS actions', [(a.name, a.frame_range[:]) for a in bpy.data.actions])
print('INS images', [(i.name, i.filepath, bool(i.packed_file)) for i in bpy.data.images])
arm = next(o for o in bpy.data.objects if o.type=='ARMATURE'); print('INS arm', arm.name, arm.location[:], arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None)
print('INS engine', bpy.context.scene.render.engine, bpy.context.scene.frame_start, bpy.context.scene.frame_end)
a = bpy.data.actions['A_RC_Walk']
print('INS slots', hasattr(a,'slots') and [s.identifier for s in a.slots], 'layers', hasattr(a,'layers') and len(a.layers))
