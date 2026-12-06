# One object of the scene graph, as the navigation node sees it.
#
# Used on two topics:
#   scene_graph/target          a new navigation target
#   scene_graph/object_updates  status changes of objects already in the graph
#
# header.frame_id is the frame of `centroid` (the scene-graph map frame,
# not necessarily the Nav2 global frame).

uint8 STATUS_ACTIVE=0   # observed where the graph says it is
uint8 STATUS_STALE=1    # its support changed and it was not seen since; centroid is the best guess
uint8 STATUS_REMOVED=2  # gone from the scene

std_msgs/Header header
string id                    # scene-graph node id, e.g. "dining table_0"
string class_name
geometry_msgs/Point centroid
uint8 status
