import inspect

class BaseConfig:
    """
    配置基类 - 用于递归初始化所有嵌套的配置类
    
    功能说明:
    -----------
    这个类实现了配置类的自动实例化机制。在强化学习框架中，配置通常是分层的
    (如 env, terrain, control 等子配置)，这个基类可以递归地将所有嵌套的类
    转换为实例对象。
    
    使用示例:
    -----------
    class MyConfig(BaseConfig):
        class env:
            num_envs = 4096
        class control:
            kp = 10.0
    
    cfg = MyConfig()  # 自动将 env 和 control 从类转换为实例
    """
    
    def __init__(self) -> None:
        """ 
        递归初始化所有成员类
        忽略所有以 '__' 开头的名称（内置方法）
        """
        self.init_member_classes(self)
    
    @staticmethod
    def init_member_classes(obj):
        """
        递归初始化对象的所有成员类
        
        参数:
        -----------
        obj : object
            需要初始化成员类的对象
            
        处理逻辑:
        -----------
        1. 遍历对象的所有属性名
        2. 跳过内置属性（如 __class__）
        3. 检查属性是否为类类型
        4. 如果是类，则实例化它，并递归处理其成员
        """
        # 遍历所有属性名
        for key in dir(obj):
            # 忽略内置属性
            if key=="__class__":
                continue
            # 获取对应的属性对象
            var = getattr(obj, key)
            # 检查属性是否为类
            if inspect.isclass(var):
                # 实例化该类
                i_var = var()
                # 将属性从类型替换为实例
                setattr(obj, key, i_var)
                # 递归初始化该实例的成员
                BaseConfig.init_member_classes(i_var)
